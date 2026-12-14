# Datasets and word vectors

Downloaded from the [Hugging Face Hub](https://huggingface.co/datasets) by `DSManager` and cached as csv files, see `nlplay/config/cache_config.yml` for the source repo of each dataset.

-  **Sentiment analysis**      : [IMDB](http://ai.stanford.edu/~amaas/data/sentiment/), [SST-2](https://nlp.stanford.edu/sentiment/), [MR](http://www.cs.cornell.edu/people/pabo/movie-review-data/)
-  **Question classification** : [TREC6, TREC50](https://trec.nist.gov/data/qa.html)
-  **Text classification**     : [20 newsgroups](http://qwone.com/~jason/20Newsgroups/), [AGNews](http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html), [Amazon Review Polarity, Amazon Review Full](https://s3.amazonaws.com/amazon-reviews-pds/readme.html) , [DBpedia](https://wiki.dbpedia.org/Datasets), [Yelp Review Polarity, Yelp Review Full](https://www.yelp.com/dataset), [Sogou News](http://wwwconference.org/www2008/papers/pdf/p457-wang.pdf), [Yahoo Answers](https://webscope.sandbox.yahoo.com/catalog.php?datatype=l) 
-  **Sentence pairs**          : [SNLI](https://nlp.stanford.edu/projects/snli/), [Quora question pairs](https://www.kaggle.com/c/quora-question-pairs) (GLUE QQP, its labelled validation split as test set), [SciTail](https://allenai.org/data/scitail), [WikiQA](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/YangYihMeek_EMNLP-15_WikiQA.pdf)

## The cache

[**DSManager / WordVectorsManager**](https://github.com/jeremypoulain/nlplay/blob/master/nlplay/data/cache.py): automatic reference and download of key datasets & pretrained vectors (Glove, FastText...), with cached text cleaning, binary pretrained vectors and a CacheManager to inspect / clear the cache.

- Datasets and vectors are cached under `~/nlplay_data_cache`; set `NLPLAY_CACHE_DIR` to use another folder.
- Each Hub dataset is pinned to a commit (`revision` in `nlplay/config/cache_config.yml`), so an update of the
  dataset on the Hub never silently changes a benchmark.
- Word-vector downloads are checked against the sha256 recorded in the same file; a file changed upstream is
  refused instead of cached. The exception is the per-language fastText Wikipedia vectors (`FASTTEXT_XXWIKI_300`),
  which have no recorded hash and are not verified.
- A refresh (`force_dl=True`) builds the new files aside and publishes all partitions together, so a reader never
  sees a mix of old and new partitions. See [architecture](architecture.md#data-cache) for the details.
