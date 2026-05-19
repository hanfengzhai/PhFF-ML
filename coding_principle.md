# Refactoring Specification (Machine-Actionable)

## Primary objective
Refactor code to be shorter and clearer while preserving behavior.

## Non-negotiable rule
- Refactored code must produce exactly the same outputs as before (numerical results, files, logs, and plots), unless a change is explicitly requested.
- Every single refactor operation (each edit/commit) must preserve exact behavior; never rely on later edits to restore correctness.

## Refactoring policy

### 1) Code structure
- Prefer class-based organization for multi-step workflows.
- Use `@staticmethod` / `@classmethod` when instance state is not required.
- Keep one blank line between method definitions.
- Avoid ad hoc domain-specific class names; use general names that can be reused.
- If a class becomes long or mixes multiple responsibilities, split it into multiple modules/classes with separate `__init__` constructors when possible.
- Any module/class split must be behavior-preserving: no change to outputs, side effects, execution order, CLI behavior, or saved artifacts.

### 2) Entry-point conventions
- For runnable scripts, prefer direct execution block:
  ```python
  if __name__ == "__main__":
      # executable code
  ```
- Do not introduce `main()` wrappers unless there is a clear need.
- For utility-only modules (e.g., `util_*.py`), omit `if __name__ == "__main__":`.

### 3) Imports and dependencies
- Minimize imports to only what is used.
- Allow compact imports when readability is not harmed.

### 4) Logging and progress bars
- Use `tqdm` for long loops when feasible.
- Inside `tqdm` loops, use `tqdm.write()` instead of `print()`.

### 5) Plotting standards
- If plotting is present, enforce:
  ```python
  plotting_params = {
      "font.family": "serif",
      "font.serif": ["Libertinus Serif"],
      "mathtext.fontset": "cm",
      "xtick.labelsize": 15,
      "ytick.labelsize": 15,
      "axes.labelsize": 15,
      "legend.fontsize": 15,
  }
  ```
- Use `fontsize=15` consistently for labels/ticks/legend unless a specific exception is required.
- Use raw-string LaTeX math labels for symbols/units in matplotlib, e.g. `r"$m^3$"`, `r"$K$"`.
- Remove decorative symbols/logos from plots unless explicitly requested.

### 6) Paths and portability
- Use `os.path.join(...)` for path composition.
- Avoid hard-coded path separators and hard-coded absolute paths.

### 7) Argparse stability
- Avoid unnecessary changes to CLI arguments and defaults.
- Preserve backward compatibility unless a breaking change is requested.

### 8) Comments and readability
- Keep comments minimal; only include comments that add necessary intent.
- Remove trailing whitespace and whitespace-only lines.
- Keep indentation consistent and left-aligned for wrapped signatures/arguments.

### 9) Compact formatting preference
- Prefer compact but readable multiline calls.
- Use a closing parenthesis on the last argument line when readability remains good:
  ```python
  obj = SomeClass(
      a=x, b=y, c=z)
  ```

## Refactoring workflow (required)
1. Identify behavior-critical paths (I/O, math transforms, plotting outputs, CLI).
2. Refactor for shorter/cleaner logic with no behavior changes.
3. Verify identical behavior by running existing checks or equivalent validation.
4. Confirm style compliance with this document before finalizing.

## Acceptance checklist
- [ ] Output-equivalence confirmed.
- [ ] No unnecessary argparse changes.
- [ ] Plot style/LaTeX/fontsize rules satisfied (if plotting exists).
- [ ] `tqdm.write()` used inside progress loops.
- [ ] Paths use `os.path.join(...)`.
- [ ] No trailing whitespace or malformed indentation.
- [ ] Names are generic and reusable.