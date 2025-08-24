.PHONY: train joint infer clean

train:
	python -m src.train --epochs 5

joint:
	python -m src.train --epochs 10 --joint

infer:
	python -m src.infer --threshold 0.90

clean:
	rm -f earlyexit.pt
