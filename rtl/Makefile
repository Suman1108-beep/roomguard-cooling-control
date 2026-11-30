PYTHON ?= python3
.NOTPARALLEL:
.PHONY: test demo rtl transport archive-fit verify
test:
	"$(PYTHON)" -m unittest discover -s tests -v
demo:
	"$(PYTHON)" -m roomguard.demo --output results --episodes 24 --test-days 4
rtl:
	"$(PYTHON)" tools/verify_rtl.py --results results
transport:
	"$(PYTHON)" tools/verify_transport_rtl.py
archive-fit:
	"$(PYTHON)" tools/fit_archived_predictors.py --traces "$(TRACES)" --output results
verify: test demo rtl transport
