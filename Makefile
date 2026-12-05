# make check runs offline and free. The run targets call OpenAI's API and cost money:
# about $1.39 for our full run of all 6 arms on both tasks. run-all also needs the local
# model, about 10 GB (see README). ARGS passes extra flags to agent.py, such as
# make run-api ARGS=--no-sandbox
ARGS ?=
.PHONY: check analyze run-api run-all screenshots

check:
	python3 --version
	python3 -m unittest discover -s tests -v
	python3 analyze.py --check

analyze:
	python3 analyze.py

run-api:
	python3 agent.py --arms as_is rule api_replace api_front --runs 20 --max-cost 3 $(ARGS)

run-all:
	.venv/bin/python agent.py --runs 20 --max-cost 3 $(ARGS)

screenshots:
	python3 docs/setup/render.py
