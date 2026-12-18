# keybridge: neural decryption of historical simple and homophonic substitution ciphers with known keys

Archives hold many cipher keys whose ciphertexts have never been identified, and many ciphertexts whose keys are unknown. This tool helps connect the two. For a **known key**, it trains a small neural network on synthetic examples. That network then reads authentic ciphertexts written with the key, and fails visibly on ciphertexts written with other keys.

**Trained models:** [huggingface.co/mbruton/keybridge-models](https://huggingface.co/mbruton/keybridge-models) · **Python package:** [pypi.org/project/keybridge](https://pypi.org/project/keybridge/) (`pip install keybridge`)

The method and its evaluation are described in a paper currently under review; the reference will be added here on publication.

## Three ways to use it

| | What it does | Where it runs |
|-|--------------|---------------|
| **① Train a model for your key** | You provide a key and plaintext in the cipher's language; you get a trained model and, optionally, a draft decryption of your transcription. | [Open in Colab](https://colab.research.google.com/github/mbruton0426/keybridge/blob/main/notebooks/1_train_your_own_model.ipynb) · [Guide](https://github.com/mbruton0426/keybridge/blob/main/docs/TRAINING_GUIDE.md) |
| **② Read or scan a ciphertext** | Runs your transcription through one model, or all models in the [shared collection](https://huggingface.co/mbruton/keybridge-models). Ranks which keys it fits and which language the result reads like. | [Open in Colab](https://colab.research.google.com/github/mbruton0426/keybridge/blob/main/notebooks/2_read_or_scan_a_ciphertext.ipynb) · [Guide](https://github.com/mbruton0426/keybridge/blob/main/docs/READING_AND_SCANNING_GUIDE.md) |
| **Local version** | The same as ① and ② from the command line, entirely on your own computer. It can run fully offline. | [Install and use](https://github.com/mbruton0426/keybridge/blob/main/docs/LOCAL_INSTALL.md) |

The Colab notebooks need only a Google account and a web browser. Nothing has to be installed, and no code has to be written. Keys and transcriptions are simple text files in one standard format (symbols separated by spaces): see **[Key file format](https://github.com/mbruton0426/keybridge/blob/main/docs/KEY_FORMAT.md)** and **[Transcription format](https://github.com/mbruton0426/keybridge/blob/main/docs/TRANSCRIPTION_FORMAT.md)**.

For research use, `keybridge evaluate` scores a model's reading of an authentic ciphertext against its key (F1 with confidence intervals), as reported in the paper; see [LOCAL_INSTALL.md](https://github.com/mbruton0426/keybridge/blob/main/docs/LOCAL_INSTALL.md#score-a-reading-against-the-key-research).

## What it can and cannot do

**It can**
- produce **draft decryptions** of transcribed ciphertexts written with a known key;
- help judge **whether a ciphertext was written with a given key**: text in the key comes out readable, text in another key comes out as nonsense;
- **rank** the keys in a collection by how well a ciphertext fits them, and say which language each output reads most like.

**It cannot**
- find an **unknown** key. A key, or at least the full table of which symbol means what, must already be known;
- replace expert review. All outputs are drafts for an expert to check, and the ranking only suggests which drafts to read first.

**Cipher features that are not supported**

The tool handles simple and homophonic substitution, where each cipher symbol stands for one entry of the key (a simple substitution cipher is the special case with one symbol per letter): a letter, a group of letters, a whole word (nomenclature), a word gap, a null, or a "repeat the previous letter" sign. Since version 1.2 it also handles:

- **Symbols with several readings (polyphones),** written in the key as one unit with the readings separated by a bar, e.g. `"[CHE|CHI]"`. The model reads the symbol as `[CHE|CHI]` and leaves the choice to you.
- **Cancel signs,** written `[-]` (cancels a symbol, syllable or word next to it) and `[DEL-START]` / `[DEL-END]` (start and end of a cancelled stretch). The model learns to recognise the signs and shows them in the reading; it does not delete the cancelled text for you.

The following are **not** supported:

- **Context-dependent rules.** Symbols whose meaning depends on their position or on neighbouring symbols.
- **Other cipher types.** Polyalphabetic ciphers (where the key changes during the text), transposition, and codebooks that need more than a symbol-for-unit table.

Python users can imitate some of these with custom edits (see the guides).

**Digit ciphers written as running digits are supported** (since version 1.1). For keys whose codes are all digits (optionally with marks such as a dot on top), the model reads the ciphertext digit by digit and finds where each code starts, so the code boundaries need not be known. See [Digit ciphers](https://github.com/mbruton0426/keybridge/blob/main/docs/TRANSCRIPTION_FORMAT.md#digit-ciphers-running-digits).

## Privacy

In Colab, files are processed on Google's servers for the length of a session, and are deleted when it ends unless you save them to Google Drive. Nothing is shared unless you choose to share a trained model. For full control, use the [local version](https://github.com/mbruton0426/keybridge/blob/main/docs/LOCAL_INSTALL.md).

## Repository contents

| Folder | Contents |
|--------|----------|
| `notebooks/` | The two Colab notebooks (generated by `tools/build_notebooks.py`). |
| `src/keybridge/` | The Python package used by the notebooks and the command line. |
| `docs/` | Guides for users, and [setup notes for maintainers](https://github.com/mbruton0426/keybridge/blob/main/docs/MAINTAINER_SETUP.md). |
| `examples/` | Example keys (Maximilian II, Copiale) and a synthetic transcription. |
| `tools/` | Scripts for building the notebooks and the language statistics. |
| `hf_collection_template/` | Template for the Hugging Face model collection. |
| `LICENSE`, `LICENSE-CC-BY-4.0.txt`, `CITATION.cff` | Licences and citation information. |
| `CHANGELOG.md` | What changed in each version. |

## Licence and citation

- **Code** (`src/`, `tools/`, `notebooks/`): [MIT licence](https://github.com/mbruton0426/keybridge/blob/main/LICENSE).
- **Models, keys, language profiles and documentation:** [CC BY 4.0](https://github.com/mbruton0426/keybridge/blob/main/LICENSE-CC-BY-4.0.txt).

You may use and adapt all of it for any purpose. If you use the tool, its models or its keys in your work, please cite the publication above. GitHub's "Cite this repository" button gives the reference ([CITATION.cff](https://github.com/mbruton0426/keybridge/blob/main/CITATION.cff)). When you use a model from the shared collection, please also credit the original source of its key, given in the model's description.
