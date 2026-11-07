# Retained SM120 FlashInfer sources

This directory keeps the exact native sources used by the TK300 candidate
indexer measurement. See [setup, provenance and measured behavior](../../docs/design/tk300_sparse_indexer.md).

`sources.json` pins FlashInfer #7085/#8740 and the adapted file hashes.
`stage.py --output <new-directory>` puts these files inside a complete installed
FlashInfer 0.7.2.post1 package. It does not initialize CUDA or change the installed
package. Use the staged directory on `PYTHONPATH` for the worker lifetime.

The README inside `sm120_dsa_indexer` is the original upstream design and
benchmark document. The TK300 serving results and local adaptations are
documented separately in the linked project documentation.
