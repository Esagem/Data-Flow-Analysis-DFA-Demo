# analysis.py
# Captures a simple "flow of execution" / taint-style value flow for calc.py using ast.
# Expected example flow: -100->val2->v2->res->900

import ast
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ProvenanceValue:
    """
    value: the concrete value computed (int/float/str/etc.)
    paths: maps a SOURCE (literal string, e.g. "-100") -> path tokens (e.g. ["-100","val2","v2","res"])
    """
    value: Any
    paths: Dict[str, List[str]] = field(default_factory=dict)

    @staticmethod
    def literal(val: Any) -> "ProvenanceValue":
        s = str(val)
        return ProvenanceValue(val, {s: [s]})

    @staticmethod
    def plain(val: Any) -> "ProvenanceValue":
        # No provenance tracked (e.g., None, objects, or untracked)
        return ProvenanceValue(val, {})

    def assign_to(self, name: str) -> "ProvenanceValue":
        if not self.paths:
            return ProvenanceValue(self.value, {})
        return ProvenanceValue(self.value, {src: path + [name] for src, path in self.paths.items()})

    def merge(self, other: "ProvenanceValue", new_value: Any) -> "ProvenanceValue":
        merged: Dict[str, List[str]] = {}
        for src, path in self.paths.items():
            merged[src] = path[:]
        for src, path in other.paths.items():
            merged[src] = path[:]
        return ProvenanceValue(new_value, merged)


@dataclass
class AnalysisGraph:
    """Explicit data-flow graph captured during analysis.

    edges: list of (src, dst) assignments/flows
    adj: adjacency list representation for quick traversal
    """
    edges: List[Tuple[str, str]] = field(default_factory=list)
    adj: Dict[str, List[str]] = field(default_factory=dict)

    def add_edge(self, src: str, dst: str) -> None:
        self.edges.append((src, dst))
        self.adj.setdefault(src, []).append(dst)


class MiniAstInterpreter:
    """
    A tiny interpreter for the subset used in calc.py:
      - literals, names, unary minus, binop +/-
      - tuple assignment/unpacking
      - if/elif via nested If nodes
      - function calls to locally-defined functions
      - return
    It also tracks provenance paths from literals through variable bindings.
    """

    def __init__(self, module_ast: ast.Module):
        self.module = module_ast
        self.graph = AnalysisGraph()
        self.functions: Dict[str, ast.FunctionDef] = {
            n.name: n for n in module_ast.body if isinstance(n, ast.FunctionDef)
        }

    def eval_expr(self, node: ast.AST, env: Dict[str, ProvenanceValue]) -> ProvenanceValue:
        if isinstance(node, ast.Constant):
            # Track simple primitives as sources
            if isinstance(node.value, (int, float, str)):
                return ProvenanceValue.literal(node.value)
            return ProvenanceValue.plain(node.value)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = self.eval_expr(node.operand, env)
            val = -inner.value
            # If it came from a numeric literal, re-root the source to the negated literal
            new_paths: Dict[str, List[str]] = {}
            if inner.paths:
                for src in inner.paths.keys():
                    try:
                        num = float(src) if "." in src else int(src)
                        neg_src = str(-num)
                        new_paths[neg_src] = [neg_src]
                    except Exception:
                        # If not numeric, just keep what we have
                        new_paths[src] = inner.paths[src][:]
            return ProvenanceValue(val, new_paths)

        if isinstance(node, ast.Name):
            return env.get(node.id, ProvenanceValue.plain(None))

        if isinstance(node, ast.Tuple):
            # Used for RHS tuples in tuple-unpacking; values are enough here.
            return ProvenanceValue.plain(tuple(self.eval_expr(e, env).value for e in node.elts))

        if isinstance(node, ast.BinOp):
            left = self.eval_expr(node.left, env)
            right = self.eval_expr(node.right, env)
            if isinstance(node.op, ast.Add):
                val = left.value + right.value
            elif isinstance(node.op, ast.Sub):
                val = left.value - right.value
            else:
                raise NotImplementedError(f"BinOp not supported: {type(node.op).__name__}")
            return left.merge(right, val)

        if isinstance(node, ast.Compare):
            left = self.eval_expr(node.left, env).value
            right = self.eval_expr(node.comparators[0], env).value
            if isinstance(node.ops[0], ast.Eq):
                return ProvenanceValue.plain(left == right)
            raise NotImplementedError(f"Compare not supported: {type(node.ops[0]).__name__}")

        if isinstance(node, ast.Call):
            # Only support calling locally-defined functions like simpleCalculator(...)
            if isinstance(node.func, ast.Name) and node.func.id in self.functions:
                fn = self.functions[node.func.id]
                args = [self.eval_expr(a, env) for a in node.args]
                return self.exec_function(fn, args)

            # Ignore print / format for this assignment’s flow output
            return ProvenanceValue.plain(None)

        # Things like Attribute/format/etc. are irrelevant to the taint flow target
        return ProvenanceValue.plain(None)

    def _record_edges_from_paths(self, pv: ProvenanceValue, dest: str) -> None:
        """Record graph edges from the last token in each provenance path to dest."""
        for _src, path in pv.paths.items():
            if not path:
                continue
            self.graph.add_edge(path[-1], dest)

    def exec_stmts(
        self, stmts: List[ast.stmt], env: Dict[str, ProvenanceValue]
    ) -> Optional[ProvenanceValue]:
        for st in stmts:
            if isinstance(st, ast.Assign):
                # Handle tuple unpacking: val1, val2, op = 1000, -100, '+'
                if (
                    len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Tuple)
                    and isinstance(st.value, ast.Tuple)
                ):
                    for targ, elt in zip(st.targets[0].elts, st.value.elts):
                        if not isinstance(targ, ast.Name):
                            raise NotImplementedError("Only Name targets supported in tuple unpacking")
                        base = self.eval_expr(elt, env)
                        self._record_edges_from_paths(base, targ.id)
                        pv = base.assign_to(targ.id)
                        env[targ.id] = pv
                    continue

                # Normal assignment
                rhs = self.eval_expr(st.value, env)

                # IMPORTANT: If RHS is a function call, DON'T append caller variable name.
                # This makes the flow stop at the function’s internal variable (res),
                # matching the example: -100->val2->v2->res->900
                rhs_is_call = isinstance(st.value, ast.Call)

                for targ in st.targets:
                    if not isinstance(targ, ast.Name):
                        raise NotImplementedError("Only Name assignment targets supported")
                    # Record the flow edge(s) from the RHS sources to the LHS variable.
                    self._record_edges_from_paths(rhs, targ.id)
                    env[targ.id] = rhs if rhs_is_call else rhs.assign_to(targ.id)

            elif isinstance(st, ast.If):
                test_val = self.eval_expr(st.test, env).value
                branch = st.body if test_val else st.orelse
                ret = self.exec_stmts(branch, env)
                if isinstance(ret, ProvenanceValue):
                    return ret

            elif isinstance(st, ast.Return):
                return self.eval_expr(st.value, env)

            elif isinstance(st, ast.Expr):
                # Ignore expression statements (prints)
                continue

            else:
                raise NotImplementedError(f"Statement not supported: {type(st).__name__}")

        return None

    def exec_function(self, fn: ast.FunctionDef, args: List[ProvenanceValue]) -> ProvenanceValue:
        local_env: Dict[str, ProvenanceValue] = {}

        # Bind args to params, appending the param name in each provenance path
        for param_node, arg_pv in zip(fn.args.args, args):
            param = param_node.arg
            # Record the flow edge(s) from the argument into the parameter binding.
            self._record_edges_from_paths(arg_pv, param)
            local_env[param] = ProvenanceValue(
                arg_pv.value,
                {src: path + [param] for src, path in arg_pv.paths.items()},
            )

        ret = self.exec_stmts(fn.body, local_env)
        return ret if isinstance(ret, ProvenanceValue) else ProvenanceValue.plain(None)

    def run_main(self) -> Dict[str, ProvenanceValue]:
        env: Dict[str, ProvenanceValue] = {}
        for st in self.module.body:
            if isinstance(st, ast.If):
                # In calc.py this is the __name__ == '__main__' guard.
                # We run it unconditionally for the assignment.
                self.exec_stmts(st.body, env)
        return env


def main(calc_path: str = "calc.py") -> None:
    with open(calc_path, "r", encoding="utf-8") as f:
        src = f.read()

    module = ast.parse(src, filename=calc_path)
    interp = MiniAstInterpreter(module)
    env = interp.run_main()

    # The result of calling simpleCalculator is assigned to `data` in calc.py.
    pv = env.get("data")
    if pv is None:
        print("No `data` result found. Did calc.py change?")
        return

    # Print flows for each literal source that contributed to the final value
    # Format: <source>->...-><last_var>-><final_value>
    for source, path in pv.paths.items():
        print("->".join(path + [str(pv.value)]))

    # Shows the explicit graph structure
    print("EDGES:", interp.graph.edges)


if __name__ == "__main__":
    main()