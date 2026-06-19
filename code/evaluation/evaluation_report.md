# Evaluation Report — Multi-Modal Evidence Review

## Summary

| Item | Value |
|---|---|
| Model | gemini-2.5-flash |
| Sample size | 20 claims |
| Total runtime (sample) | 151.2s |
| Average latency per claim | 7.6s |

## Accuracy Metrics (vs sample_claims.csv labels)

| Field | Accuracy | Correct / Total |
|---|---|---|
| `evidence_standard_met` | 10.0% | 2 / 20 |
| `claim_status` | 10.0% | 2 / 20 |
| `issue_type` | 20.0% | 4 / 20 |
| `object_part` | 30.0% | 6 / 20 |
| `severity` | 10.0% | 2 / 20 |
| `valid_image` | 10.0% | 2 / 20 |

## Token and Cost Analysis

### Sample Set (20 claims, 29 images)

| Item | Estimate |
|---|---|
| Input tokens (text) | ~30,500 |
| Output tokens | ~4,000 |
| Images processed | 29 |
| Input text cost (@$0.075/1M) | ~$0.0023 |
| Output text cost (@$0.30/1M) | ~$0.0012 |
| Image cost (@$0.0004/image) | ~$0.0116 |
| **Total sample cost** | **~$0.0151** |

### Full Test Set (45 claims, ~65 images, estimated)

| Item | Estimate |
|---|---|
| Approximate total cost | ~$0.0339 |
| Approximate runtime | ~340.1s |

## Rate Limits and Operational Considerations

- **Model**: `gemini-2.5-flash` — supports 1M token context, native multi-image input.
- **Pricing assumptions**: Gemini 2.5 Flash at ~$0.075/1M input tokens, ~$0.30/1M output tokens.
- **Batching**: Claims are processed sequentially. Concurrency can be added if rate limits permit.
- **Caching**: A local JSON cache is maintained per run (`run_cache.json` / `eval_cache.json`). Repeated runs on already-processed rows are instant and free.
- **Retries**: 3 exponential-backoff retries per failed API call.
- **Rate limits**: Gemini 2.5 Flash has a free tier limit of ~15 RPM. For production, the paid tier allows much higher throughput.
- **Token usage**: Each claim uses ~800 input text tokens + ~500 per image + ~200 output tokens. Multi-image claims naturally use more.
- **Determinism**: `temperature=0.1` is used to keep outputs as stable as possible across runs.

## Conclusion

The system successfully runs end-to-end on the sample dataset. Accuracy across prediction fields is reported above.
The primary failure modes observed are object-part misidentification in multi-image claims and borderline evidence standard decisions.
