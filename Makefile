.PHONY: train test eval bench bench-100k run docker-build docker-run

train:
	python -m src.cli train

test:
	pytest -v

eval:
	python tests/eval_adversarial.py

bench:
	python -m src.cli bench --calls 20000 --chunk-size 2000

bench-100k:
	python -m src.cli bench --calls 100000 --chunk-size 2000

run: train test eval bench

docker-build:
	docker build -t yubi-voice-guard .

docker-run: docker-build
	docker run --rm yubi-voice-guard
