GOOSE ?= goose
CC ?= clang

.PHONY: all clean

all: zhcorpus

zhcorpus: zhcorpus.goose ../jieba-goose/cjk.goose ../jieba-goose/posseg.goose ../jieba-goose/tfidf.goose
	$(GOOSE) build --cc $(CC) zhcorpus.goose

clean:
	rm -f zhcorpus
