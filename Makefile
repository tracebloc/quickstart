# quickstart: the notebooks' checkers, their mutation rows, and the pre-push hook.
# CI runs tests.yml (`make wiring`, posted as `Unit tests`) on a pull request; zoo-paths.yml runs
# `make zoo-paths` on develop pushes and nightly, and records it on a pull request
# without blocking, so `make check` is the only pre-merge run that can fail on it.
# The mutation rows (`rows:` in .github/mutation-coverage.yml) run in CI only on the
# weekly schedule, as mutation-nightly.yml's `make mutation-nightly`, and `make check` leaves them out: mutation is the weekly tier, not the pre-push one.
# Run `make mutations` yourself after editing a rule.
#
#   make check             the zoo-paths and wiring checkers
#   make templates         the retired D9 template rules, which `make check` leaves out
#   make mutations         every mutation row, under this interpreter
#   make mutation-nightly  every mutation row, with the SDK installed: the weekly run
#   make setup             install this clone's pre-push hook, which runs `make check`
#   make install-hooks     the same hook alone; `make hooks-status` says whether it is current
#
# The checkers are stdlib Python. check_templates.py cross-checks the SDK when
# `tracebloc` is importable and prints a note when it is not; `make mutation-nightly`
# installs it for the rows that need it. check_zoo_paths.py needs a model-zoo checkout: ZOO is the
# sibling clone by default, and the check fails, never skips, without one;
# `make mutation-nightly` clones the public zoo when ZOO does not exist.
# check_mutation_wiring.py --run reads the rows from the declaration, so no list of
# them is kept here.

PYTHON ?= python3
ZOO ?= ../model-zoo
WIRING = $(PYTHON) scripts/check_mutation_wiring.py

.DEFAULT_GOAL := check
.PHONY: check templates zoo-paths wiring mutations mutation-nightly setup

# `templates` is retired from `check`: the SDK's notebook render tests hold the D9 rules.
# Its checker stays while the weekly mutation row still runs it.
check: zoo-paths wiring

templates:
	$(PYTHON) scripts/check_templates.py

zoo-paths:
	$(PYTHON) scripts/check_zoo_paths.py --zoo $(ZOO)

wiring:
	$(WIRING)

# This interpreter as it is: without the SDK, the rows that need it skip, and say so.
mutations:
	$(WIRING) --run --local --zoo "$(ZOO)"

mutation-nightly:
	$(WIRING) --run --zoo "$(ZOO)"

# setup: nothing to install but the hook; the checkers need only python3.
setup:
	@$(MAKE) --no-print-directory install-hooks

# The one pre-push installer, generated: `make install-hooks` writes the hook that runs
# `make check`, `make hooks-status` says whether it is current. Never edit
# .github/install-hooks.mk here; it is rendered from the org's canonical copy.
include .github/install-hooks.mk
