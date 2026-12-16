# ByteIAAS Decode optimizations

These optimizations extend the upstream vLLM Decode paths. Each path retains
its supported model, hardware and input checks and uses the upstream fallback
when those checks do not match.

## Bounded streaming prompt initialization

The fast incremental detokenizer initializes ByteLevel streams with a
UTF-8-safe suffix of 4–32 prompt tokens. This bounds the prompt work performed
when the first generated token reaches the stream, including for long prompts.

Short prompts retain their complete context. Other decoder types, unsafe or
empty decoded suffixes, and decoder errors also retain the complete prompt.
Special-token handling and the generated text follow the existing DecodeStream
behavior. This optimization requires no additional setting.
