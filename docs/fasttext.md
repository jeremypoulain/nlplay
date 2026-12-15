# fastText

## Installing fastText

`FastTextClassifier` (scikit-learn) and the fastText vector tools need the `fasttext` package, which is not part of
the core install. `fasttext==0.9.2` is only published as a source package and its build fails on recent setups:
`setup.py` imports pybind11 before installing it, and GCC 13 or newer rejects `src/args.cc`
(`'uint64_t' was not declared`). It needs a C++ compiler and the Python headers (`python3.x-dev` for the system
Python); build it first, then install the extra or the other requirements:

```bash
pip install pybind11 setuptools wheel numpy
CXXFLAGS="-include cstdint" pip install --no-build-isolation fasttext==0.9.2
pip install "nlplay-ml[fasttext]"  # or: pip install -r requirements.txt from a clone
```

With [uv](https://docs.astral.sh/uv/), a uv managed Python ships the headers:

```bash
uv venv --managed-python --python 3.12
uv pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install pybind11 setuptools wheel numpy
CXXFLAGS="-include cstdint" uv pip install --no-build-isolation fasttext==0.9.2
uv pip install -r requirements.txt
```

Do not replace it with the `fasttext-wheel` binary package: with NumPy 2 its batch `predict` returns the probability of
the top label for every label, which breaks `FastTextClassifier.predict_proba`. The build from source above works with
NumPy 2 for the batch predictions nlplay uses (fastText's own single string `predict` fails on `np.array(copy=False)`).

## Creating smaller fastText vector files

Meta's pre-trained fastText vectors are distributed with 300 dimensions. To create, for example, a 50-dimensional
`.vec` file, download the binary Common Crawl model and use fastText's PCA-based
[dimension reducer](https://fasttext.cc/docs/en/crawl-vectors.html#adapt-the-dimension):

```python
import fasttext
import fasttext.util

# Downloads and decompresses cc.en.300.bin in the current directory.
fasttext.util.download_model("en", if_exists="ignore")
model = fasttext.load_model("cc.en.300.bin")
fasttext.util.reduce_model(model, 50)
model.save_model("cc.en.50.bin")

# Set this to None to export the complete vocabulary. Keeping only the most
# frequent words makes the text file considerably smaller.
max_words = 100_000
words = model.get_words()
if max_words is not None:
    words = words[:max_words]

with open("cc.en.50.vec", "w", encoding="utf-8") as output:
    output.write(f"{len(words)} {model.get_dimension()}\n")
    for word in words:
        vector = model.get_word_vector(word)
        values = " ".join(f"{value:.7g}" for value in vector)
        output.write(f"{word} {values}\n")
```

Reducing the dimension shrinks every vector but does not reduce the vocabulary; `max_words` controls that second part.
The words returned by `get_words()` are ordered by frequency, so the example retains the 100,000 most frequent words.
When loading the resulting file as pretrained vectors, set the model's embedding dimension to `50` as well.
