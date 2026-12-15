# Real RIPE Atlas API responses

What the dry run's fake Atlas API (`onnet/dryrun/world_server.py`) is checked against in
`tests_onnet/test_real_formats.py`, part B. Recorded 2026-12-15.

Nothing here needed an account: every capture is an unauthenticated `GET` of a public object
(`curl -A curl-format-check -H "Accept: application/json"`). No measurement was created and no API key
was used. The fixture tree contains no credential (a test checks that).

## captured/ - GENUINE

`captured/index.json` lists, per file, the exact URL, the HTTP status, the relevant response headers and
how the body was trimmed. Objects that were kept are byte-for-byte what the API sent (re-indented).

| file | what |
|---|---|
| `error_401_credits.json`, `error_401_measurements_my.json` | the body of a request without a key to an endpoint that needs one: **401** (not 403), `WWW-Authenticate: Key` |
| `error_404_measurement.json`, `error_404_measurement_latest.json` | unknown measurement id |
| `error_400_measurement_id.json`, `error_400_invalid_status.json` | the 400 envelope: `detail` "There was a problem with your request", `code` 102, `errors: [{source: {pointer or parameter}, detail}]` |
| `error_404_invalid_page.json`, `error_405.json` | page beyond the last one; method not allowed |
| `measurement_oneoff_icmp_packets2.json`, `..._packets3.json` | metadata of two public one-off IPv4 ICMP traceroutes (status Stopped) |
| `measurements_list_{stopped,ongoing,specified,failed,no_suitable_probes,forced_to_stop}.json` | list pages (paging keys) with one-off traceroutes in each status: `status.when` and `stop_time` are null while Ongoing |
| `measurements_list_status_names.json` | `status=` accepts comma-separated names as well as ids |
| `measurement_builtin_5001.json` | the built-in traceroute to K-root |
| `results_oneoff_icmp_packets2.json`, `latest_oneoff_icmp_packets2.json` | result objects of a packets=2 one-off (what the wrapper requests): `results/` and `latest` (asked without trailing slash, as cousteau does) return the same JSON **list** |
| `results_oneoff_not_reached.json` | destination not reached (five silent hops, then hop 255); an old firmware without `mver` |
| `results_irregular_builtin_5001.json` | irregular results: `{"hop": 1, "error": ...}` without `result`, `late`, `dup`, `err`, `icmpext`, `itos`, `ittl`, private first hops, `src_addr` != `from` |
| `results_probe_not_in_measurement.json` | `probe_ids` naming a probe that did not take part: `[]` |
| `probe_1.json`, `probes_page1.json`, `probes_page2.json`, `probes_id_in.json` | probe object; list paging (`next` / `previous` URLs); `id__in` with an unknown id |
| `probes_page_size_501.json`, `probes_page_size_default.json` | `page_size` above 500 is clamped to 500; `/probes/` defaults to 100 |
| `stats_200_public_oneoff_traceroutes.json` | DERIVED from two genuine list pages (200 one-off IPv4 traceroutes): `credits_per_result` per (protocol, packets, size) = 20 x packets; stop - start = 304..360 s; results arrive 58..103 s after `start_time` |
| `wrapper_2024_results_shape.json` | GENUINE, not from the API: three probes of one advertisement of the 2024 paper run (`runs/1714269920-actual_third_prototype-sparse/sparse/tmp_ripe_results-1714747008.pkl`), in the shape `results_obtain` stored |

## composed/ - written from documentation, NOT recorded

Creating a measurement, reading the credit balance and hitting a quota need an account, so these could
not be recorded. Each file says here where its content comes from.

| file | source | confidence |
|---|---|---|
| `create_201.json` | API manual, "Creating measurements - The Response" (`{"measurements": [id, ...]}`); OpenAPI `CreateResponse` | documented |
| `credits_200.json` | keys and types of OpenAPI schema `Account` (`openapi_excerpt.json`); values invented | keys documented |
| `openapi_excerpt.json` | https://atlas.ripe.net/api/v2/openapi-v3/?format=json (OpenAPI 3.0.3, API reference 2.6.0): `Account`, `CreateResponse`, `MeasurementStatus` (0 Specified, 1 Scheduled, 2 Ongoing, 4 Stopped, 5 Forced to stop, 6 No suitable probes, 7 Failed, 8 Archived), parameters | GENUINE excerpt of a public document |
| `error_400_daily_spending_limit.json` | the body quoted on the ripe-atlas mailing list, 4 Apr 2021, thread 'Spurious "would violate your maximum daily spending limit"' (the quote ends after the detail; the closing brackets are added) | quoted |
| `error_400_not_enough_credit.json` | text quoted on the ripe-atlas mailing list, Dec 2013 (`{"error": {"code": 104, "message": "You do not have enough credit to schedule this measurement."}}`), put into today's 400 envelope | text quoted, envelope assumed |
| `error_400_same_target.json` | text quoted on the ripe-atlas mailing list, Jul 2024 ("We do not allow more than 25 concurrent measurements to the same target: google.com"), put into today's 400 envelope | text quoted, envelope assumed |
| `error_400_field_required.json` | API manual, "Error handling", the example verbatim | documented |
| `error_400_concurrent_measurements.json` | the quota exists (docs: "Up to 100 simultaneous measurements"); **the text is invented** | UNVERIFIED text |
| `error_400_daily_results_limit.json` | the quota exists (docs: "Up to 100,000 results can be generated per day"); **the text is invented** by analogy with the spending limit | UNVERIFIED text |
| `error_400_too_many_probes.json` | the quota exists (docs: "Up to 1000 probes may be used per measurement"); **the text is invented** | UNVERIFIED text |
| `error_403_invalid_key.json` | API manual: "403 Forbidden - invalid or missing API key" (a MISSING key is 401 in the genuine capture); **the text is invented** | status documented, text UNVERIFIED |
| `error_429_throttled.json` | API manual, "Rate limiting": HTTP 429; body = genuine envelope with Django REST framework's throttle text | status documented, text UNVERIFIED |
| `error_503_gateway.html` | an nginx 503 page: what a proxy answers when the application is away (cousteau then returns the text, not a dict) | assumed |

Because the texts marked UNVERIFIED are guesses, the wrapper's classification
(`Resilient_Advertisement/start_measurement.py: classify_error`) keys on the words a real message must
contain ("credit", "daily ... limit", "concurrent measurement") and on the HTTP status, not on whole sentences.

## Limits and costs (documentation)

* Quotas, https://atlas.ripe.net/docs/getting-started/user-defined-measurements.html : up to 100
  simultaneous measurements; up to 1000 probes per measurement; up to 100,000 results per day; up to
  1,000,000 credits per day; up to 25 periodic and 25 one-off measurements of the same type against the
  same target at any time.
* Cost, https://atlas.ripe.net/docs/getting-started/credits.html : traceroute unit cost =
  10 x N x (int(S/1500) + 1), N packets (default 3), S packet size; a one-off result costs twice that.
  The wrapper asks for packets=2, one-off: 40 credits per probe (the genuine statistics agree).
* Paging, API manual "Pagination": `page_size` default 50, maximum 500; follow `next`.
* The API manual says `latest/` answers an object keyed by probe id; the genuine answer is a list.
