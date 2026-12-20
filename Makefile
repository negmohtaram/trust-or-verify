.PHONY: test lint smoke report

test:
	pytest -q

lint:
	ruff check src tests
	ruff format --check src tests

# CPU only: rebuild the episodes and compare with the committed summary, then the cheap
# baselines and the toy training check.
smoke:
	python -m trustrl.faults --check
	python -m trustrl.baselines > /dev/null
	python -m trustrl.toy_bandit > /dev/null
	@echo "smoke ok"

# Rebuild tables, intervals and the plot from the committed outputs/eval files.
report:
	python -m trustrl.report
