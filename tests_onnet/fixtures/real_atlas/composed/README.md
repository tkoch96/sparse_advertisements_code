# tests_onnet/fixtures/real_atlas/composed

RIPE Atlas responses that need an account (creating a measurement, reading credits, hitting a quota),
so they were written from the API documentation, mailing-list quotes or assumption, NOT recorded.
Read by part B of `tests_onnet/test_real_formats.py`. The source and confidence of every file
(documented, quoted, or UNVERIFIED text) is in the table in `../README.md`.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `create_201.json` | Response to creating a measurement (`{"measurements": [id]}`). | `test_real_formats.py` |
| `credits_200.json` | Credit balance; keys from the OpenAPI `Account` schema, values invented. | `test_real_formats.py` |
| `openapi_excerpt.json` | Genuine excerpt of the public OpenAPI document (`Account`, `CreateResponse`, measurement status codes). | `test_real_formats.py` |
| `error_400_daily_spending_limit.json` | Daily spending limit reached (body quoted from the ripe-atlas mailing list). | `test_real_formats.py` |
| `error_400_not_enough_credit.json` | Not enough credit (text quoted, envelope assumed). | `test_real_formats.py` |
| `error_400_same_target.json` | Too many concurrent measurements to the same target (text quoted, envelope assumed). | `test_real_formats.py` |
| `error_400_field_required.json` | A required field is missing (the API manual's example). | `test_real_formats.py` |
| `error_400_concurrent_measurements.json` | Too many concurrent measurements (quota documented, text invented). | `test_real_formats.py` |
| `error_400_daily_results_limit.json` | Daily results limit reached (quota documented, text invented). | `test_real_formats.py` |
| `error_400_too_many_probes.json` | Too many probes in one measurement (quota documented, text invented). | `test_real_formats.py` |
| `error_403_invalid_key.json` | Invalid API key (text invented, status documented). | `test_real_formats.py` |
| `error_429_throttled.json` | Rate limiting (status documented, text assumed). | `test_real_formats.py` |
| `error_503_gateway.html` | An nginx 503 page, as a proxy would answer when the service is away. | `test_real_formats.py` |
| `README.md` | This file. | |
