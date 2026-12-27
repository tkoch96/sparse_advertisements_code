# route_parser

The 2024 copy of PEERING's `bird-route-parser` with the `--peers` mode that `get_peers_from_routes.py`
needs (the current PEERING client's parser has no such mode, and its `parsers/` package differs).
`parse.py --peers` reads a `show route ... all` dump of one Vultr site and writes the site's sessions
(peer, next hop, type, exchange) plus three side files in `PEERING_MEASUREMENTS_TMP_DIR`: customer
prefixes, which ASes carry each prefix, and the customer cone seen in AS paths.

Session types come from Vultr's informational communities: 20473:100 provider, 20473:300 private
peer, 20473:400/4000 customer, 20473:500 internal (skipped), 20473:200 exchange. An exchange route
with one large community `20473:200:X` is a route-server route when X is the route server, and a
bilateral session when X is the peer itself (2026 tagging); two such communities is the 2024 form of
a bilateral session.
