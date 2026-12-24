GOOSE ?= goose
CC ?= clang

GOOSE_BINS = bench_segment test_segment test_posseg test_all test_tfidf

VERIFY = verify-jieba verify-posseg verify-tfidf verify-textrank verify-zhcorpus

.PHONY: all goose rust zhcorpus data test perf clean $(VERIFY)

all: goose zhcorpus rust

goose: $(GOOSE_BINS)

bench_segment: jieba-goose/bench_segment.goose jieba-goose/cjk.goose jieba-goose/data/dict.bin
	$(GOOSE) build --cc $(CC) jieba-goose/bench_segment.goose

test_segment: jieba-goose/test_segment.goose jieba-goose/cjk.goose jieba-goose/data/dict.bin
	$(GOOSE) build --cc $(CC) jieba-goose/test_segment.goose

test_posseg: jieba-goose/test_posseg.goose jieba-goose/posseg.goose jieba-goose/cjk.goose jieba-goose/data/dict.bin jieba-goose/data/posseg_hmm.bin
	$(GOOSE) build --cc $(CC) jieba-goose/test_posseg.goose

test_all: jieba-goose/test_all.goose jieba-goose/cjk.goose jieba-goose/data/dict.bin
	$(GOOSE) build --cc $(CC) jieba-goose/test_all.goose

test_tfidf: jieba-goose/test_tfidf.goose jieba-goose/tfidf.goose jieba-goose/posseg.goose jieba-goose/cjk.goose jieba-goose/data/dict.bin jieba-goose/data/posseg_hmm.bin jieba-goose/data/idf.bin
	$(GOOSE) build --cc $(CC) jieba-goose/test_tfidf.goose

zhcorpus:
	$(MAKE) -C zhcorpus GOOSE=$(GOOSE) CC=$(CC)

rust:
	cd jieba-rs && cargo build --release --example hanzi_bench

data: jieba-goose/data/dict.bin jieba-goose/data/posseg_hmm.bin jieba-goose/data/finalseg_hmm.bin jieba-goose/data/idf.bin

jieba-goose/data/dict.bin: scripts/gen_dict.py jieba/jieba/dict.txt
	python3 scripts/gen_dict.py -o jieba-goose/data/dict.bin

jieba-goose/data/posseg_hmm.bin: scripts/gen_posseg.py
	python3 scripts/gen_posseg.py -o jieba-goose/data/posseg_hmm.bin

jieba-goose/data/finalseg_hmm.bin: scripts/gen_finalseg.py
	python3 scripts/gen_finalseg.py -o jieba-goose/data/finalseg_hmm.bin

jieba-goose/data/idf.bin: scripts/gen_idf.py jieba/jieba/analyse/idf.txt
	python3 scripts/gen_idf.py -o jieba-goose/data/idf.bin

# The suites are independent: `make -j5 test` runs them at the same time.
test: $(VERIFY)

$(VERIFY): verify-%:
	python3 tests/verify_$*.py

perf:
	./tests/run_perf.sh

clean:
	rm -f $(GOOSE_BINS)
	$(MAKE) -C zhcorpus clean
