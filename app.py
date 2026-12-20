from collections import OrderedDict, deque
from dataclasses import dataclass, field
import time
import streamlit as st


@dataclass
class Instruction:
    op: str
    arg: int | None = None


@dataclass
class Frame:
    func_name: str
    return_pc: int
    locals_map: dict[int, int] = field(default_factory=dict)


@dataclass
class CacheEntry:
    pc: int
    native_ops: list[str]
    exec_count: int = 1


SAMPLE_PROGRAMS: dict[str, str] = {
    "Hot Loop & Trace Optimization": """# Computes sum of 1..N in a tight loop
PUSH 0
STORE 0        # acc = 0
PUSH 1
STORE 1        # i = 1
PUSH 25
STORE 2        # limit = 25

LOOP:
LOAD 1
LOAD 2
CMP_LE
JZ DONE

LOAD 0
LOAD 1
ADD
STORE 0

PUSH 10
PUSH 2
MUL
POP            # constant folding candidate in trace

LOAD 1
PUSH 1
ADD
STORE 1
JMP LOOP

DONE:
LOAD 0
HALT
""",
    "Call Frame & Exception Trap": """# Demonstrates HLL-style frame call and division trap
PUSH 100
STORE 0
PUSH 5
CALL DIV_BY
STORE 1
LOAD 1
HALT

DIV_BY:
STORE 2
LOAD 0
LOAD 2
JZ TRAP_DIV_ZERO
DIV
RET

TRAP_DIV_ZERO:
PUSH -1
RET
""",
    "Self-Modifying Code Trap": """# Guest writes to an instruction slot to trigger SMC detection
PUSH 0
STORE 0
PUSH 7
STORE 0
# Attempt to overwrite memory slot 1 (code region boundary)
PUSH 999
STORE_CODE 1
LOAD 0
HALT
""",
}


def parse_program(source: str) -> tuple[list[Instruction], dict[str, int]]:
    labels: dict[str, int] = {}
    raw_lines: list[str] = []

    for line in source.splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if not cleaned:
            continue
        if cleaned.endswith(":"):
            label_name = cleaned[:-1].strip()
            labels[label_name] = len(raw_lines)
        else:
            raw_lines.append(cleaned)

    instructions: list[Instruction] = []
    for idx, token_line in enumerate(raw_lines):
        parts = token_line.split()
        op = parts[0].upper()
        arg: int | None = None
        if len(parts) > 1:
            target = parts[1]
            if target in labels:
                arg = labels[target]
            else:
                arg = int(target)
        instructions.append(Instruction(op=op, arg=arg))
        _ = idx

    return instructions, labels


def optimize_trace(ops: list[Instruction], start_pc: int, length: int = 6) -> list[str]:
    slice_ops = ops[start_pc : start_pc + length]
    native: list[str] = []
    i = 0
    while i < len(slice_ops):
        ins = slice_ops[i]
        # Constant folding on PUSH a, PUSH b, MUL/ADD
        if (
            i + 2 < len(slice_ops)
            and ins.op == "PUSH"
            and slice_ops[i + 1].op == "PUSH"
            and ins.arg is not None
            and slice_ops[i + 1].arg is not None
            and slice_ops[i + 2].op in {"ADD", "MUL"}
        ):
            a = ins.arg
            b = slice_ops[i + 1].arg
            folded = (a + b) if slice_ops[i + 2].op == "ADD" else (a * b)
            native.append(f"FOLD_CONST_{slice_ops[i + 2].op} -> {folded}")
            i += 3
            continue

        # Dead PUSH followed immediately by POP
        if (
            i + 1 < len(slice_ops)
            and ins.op == "PUSH"
            and slice_ops[i + 1].op == "POP"
        ):
            native.append("ELIMINATE_DEAD_PUSH_POP")
            i += 2
            continue

        arg_str = f" {ins.arg}" if ins.arg is not None else ""
        native.append(f"NATIVE_{ins.op}{arg_str}")
        i += 1
    return native


def cache_put(
    cache: OrderedDict[int, CacheEntry],
    pc: int,
    native_ops: list[str],
    capacity: int,
    policy: str,
) -> tuple[bool, int | None]:
    evicted_pc: int | None = None
    if pc in cache:
        cache[pc].exec_count += 1
        if policy == "LRU":
            cache.move_to_end(pc)
        return True, None

    if len(cache) >= capacity:
        if policy == "FIFO":
            evicted_pc, _ = cache.popitem(last=False)
        else:
            evicted_pc, _ = cache.popitem(last=False)

    cache[pc] = CacheEntry(pc=pc, native_ops=native_ops, exec_count=1)
    return False, evicted_pc


def run_vm(
    instructions: list[Instruction],
    max_steps: int,
    hot_threshold: int,
    cache_capacity: int,
    eviction_policy: str,
    smc_protection: bool,
) -> dict:
    start_time = time.perf_counter()
    pc = 0
    stack: list[int] = []
    locals_map: dict[int, int] = {}
    call_stack: list[Frame] = []
    exec_counts: dict[int, int] = {}
    code_cache: OrderedDict[int, CacheEntry] = OrderedDict()
    trace_log: list[str] = []
    traps: list[str] = []
    code_region_size = len(instructions)

    cache_hits = 0
    cache_misses = 0
    steps = 0
    halted = False

    while steps < max_steps and 0 <= pc < len(instructions):
        ins = instructions[pc]
        exec_counts[pc] = exec_counts.get(pc, 0) + 1

        if exec_counts[pc] >= hot_threshold:
            if pc in code_cache:
                cache_hits += 1
                if eviction_policy == "LRU":
                    code_cache.move_to_end(pc)
                code_cache[pc].exec_count += 1
            else:
                cache_misses += 1
                compiled = optimize_trace(instructions, pc)
                _, evicted = cache_put(
                    code_cache, pc, compiled, cache_capacity, eviction_policy
                )
                msg = f"Step {steps}: Compiled hot block @ PC={pc} into Code Cache"
                if evicted is not None:
                    msg += f" (evicted PC={evicted})"
                trace_log.append(msg)

        next_pc = pc + 1
        op = ins.op
        arg = ins.arg if ins.arg is not None else 0

        if op == "PUSH":
            stack.append(arg)
        elif op == "POP":
            if not stack:
                traps.append(f"Trap @ PC={pc}: Stack underflow on POP")
                break
            stack.pop()
        elif op == "LOAD":
            locals_map.setdefault(arg, 0)
            stack.append(locals_map[arg])
        elif op == "STORE":
            if not stack:
                traps.append(f"Trap @ PC={pc}: Stack underflow on STORE")
                break
            locals_map[arg] = stack.pop()
        elif op == "ADD":
            if len(stack) < 2:
                traps.append(f"Trap @ PC={pc}: Stack underflow on ADD")
                break
            b = stack.pop()
            a = stack.pop()
            stack.append(a + b)
        elif op == "MUL":
            if len(stack) < 2:
                traps.append(f"Trap @ PC={pc}: Stack underflow on MUL")
                break
            b = stack.pop()
            a = stack.pop()
            stack.append(a * b)
        elif op == "DIV":
            if len(stack) < 2:
                traps.append(f"Trap @ PC={pc}: Stack underflow on DIV")
                break
            b = stack.pop()
            a = stack.pop()
            if b == 0:
                traps.append(f"Trap @ PC={pc}: Divide by zero")
                break
            stack.append(a // b)
        elif op == "CMP_LE":
            if len(stack) < 2:
                traps.append(f"Trap @ PC={pc}: Stack underflow on CMP_LE")
                break
            b = stack.pop()
            a = stack.pop()
            stack.append(1 if a <= b else 0)
        elif op == "JZ":
            if not stack:
                traps.append(f"Trap @ PC={pc}: Stack underflow on JZ")
                break
            cond = stack.pop()
            if cond == 0:
                next_pc = arg
        elif op == "JMP":
            next_pc = arg
        elif op == "CALL":
            call_stack.append(Frame(func_name=f"fn_{arg}", return_pc=pc + 1))
            next_pc = arg
        elif op == "RET":
            if not call_stack:
                traps.append(f"Trap @ PC={pc}: Empty call stack on RET")
                break
            frame = call_stack.pop()
            next_pc = frame.return_pc
        elif op == "STORE_CODE":
            if not stack:
                traps.append(f"Trap @ PC={pc}: Stack underflow on STORE_CODE")
                break
            val = stack.pop()
            if smc_protection and 0 <= arg < code_region_size:
                traps.append(
                    f"SMC Precise Trap @ PC={pc}: Write ({val}) attempted on protected code slot {arg}"
                )
                break
            trace_log.append(f"Step {steps}: Self-modifying write ({val}) at slot {arg}")
        elif op == "HALT":
            halted = True
            steps += 1
            break
        else:
            traps.append(f"Trap @ PC={pc}: Unknown opcode {op}")
            break

        pc = next_pc
        steps += 1

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return {
        "pc": pc,
        "stack": stack,
        "locals": locals_map,
        "call_stack": call_stack,
        "exec_counts": exec_counts,
        "code_cache": code_cache,
        "trace_log": trace_log,
        "traps": traps,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "steps": steps,
        "halted": halted,
        "elapsed_ms": elapsed_ms,
    }


def main() -> None:
    st.set_page_config(page_title="FI1929 Virtual Machines Lab")
    st.title("Virtual Machines Emulation, Trace Optimization & Code Cache Lab")
    st.write(
        "Interactive execution engine aligned with FI1929 (Units I-V): guest bytecode interpretation, "
        "hot-block profiling, trace optimization, code cache eviction, and precise traps."
    )

    preset_name = st.selectbox("Select Guest Bytecode Program", list(SAMPLE_PROGRAMS.keys()))
    source_code = st.text_area("Guest Bytecode Source", value=SAMPLE_PROGRAMS[preset_name], height=260)

    col1, col2, col3 = st.columns(3)
    with col1:
        hot_threshold = st.slider("Hot Block Threshold", min_value=1, max_value=15, value=3)
        max_steps = st.slider("Max Execution Steps", min_value=10, max_value=1000, value=300)
    with col2:
        cache_capacity = st.slider("Code Cache Capacity (Slots)", min_value=1, max_value=12, value=4)
        eviction_policy = st.selectbox("Code Cache Replacement Policy", ["LRU", "FIFO"])
    with col3:
        smc_protection = st.checkbox("Enable Co-Designed SMC Trap Guard", value=True)
        run_clicked = st.button("Execute VM Simulation")

    try:
        instructions, labels = parse_program(source_code)
    except Exception as exc:
        st.error(f"Bytecode parse error: {exc}")
        return

    if not run_clicked:
        st.info("Configure parameters above and click Execute VM Simulation to inspect live VM state.")
        return

    result = run_vm(
        instructions=instructions,
        max_steps=max_steps,
        hot_threshold=hot_threshold,
        cache_capacity=cache_capacity,
        eviction_policy=eviction_policy,
        smc_protection=smc_protection,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Executed Steps", result["steps"])
    m2.metric("Final PC", result["pc"])
    m3.metric("Cache Hits / Misses", f"{result['cache_hits']} / {result['cache_misses']}")
    m4.metric("Elapsed (ms)", f"{result['elapsed_ms']:.3f}")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "VM State & Execution",
            "Hot Block Profiling",
            "Trace Optimizer & Cache",
            "Traps & Frame State",
        ]
    )

    with tab1:
        st.subheader("Parsed Guest Instructions")
        inst_rows = [
            {
                "PC": idx,
                "Opcode": ins.op,
                "Operand": ins.arg if ins.arg is not None else "-",
                "Exec Count": result["exec_counts"].get(idx, 0),
            }
            for idx, ins in enumerate(instructions)
        ]
        st.dataframe(inst_rows, use_container_width=True)
        st.write("Operand Stack (top at right):", result["stack"])
        st.write("Local / Register Map:", result["locals"])
        st.write("Resolved Labels:", labels)

    with tab2:
        st.subheader("Dynamic Execution & Phased Hot-Block Counts")
        prof_rows = [
            {
                "PC": pc,
                "Opcode": instructions[pc].op,
                "Executions": count,
                "Hot Status": "HOT" if count >= hot_threshold else "COLD",
            }
            for pc, count in sorted(result["exec_counts"].items())
        ]
        st.dataframe(prof_rows, use_container_width=True)

    with tab3:
        st.subheader("Optimized Trace Translations & Code Cache")
        if result["trace_log"]:
            for entry in result["trace_log"]:
                st.write(f"- {entry}")
        else:
            st.write("No new trace compilations occurred within the step budget.")

        cache_rows = [
            {
                "Guest PC": entry.pc,
                "Cache Hits Seen": entry.exec_count,
                "Translated Ops": " ; ".join(entry.native_ops),
            }
            for entry in result["code_cache"].values()
        ]
        st.dataframe(cache_rows, use_container_width=True)

    with tab4:
        st.subheader("Precise Traps & Active Call Frames")
        st.write("Halted cleanly:", result["halted"])
        st.write("Active Call Frames:", [f.func_name for f in result["call_stack"]])
        if result["traps"]:
            for trap in result["traps"]:
                st.warning(trap)
        else:
            st.write("No traps raised during execution.")


if __name__ == "__main__":
    main()
