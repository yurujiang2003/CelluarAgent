# Shopping Snapshot Drift Notes

## 2026-04-20 semantic rewrite refresh

- Runtime evaluator now enforces spec-only checks by default; legacy `{field, operator, value}` dicts are rejected at runtime.
- Shopping tasks now record `_audit.price_goal` / `_audit.promo_goal`, and the first 30 tasks differentiate `budget_cap` from explicit `min_final_price*` objectives.
- `shop_iccl1_012`, `shop_iccl1_015`, `shop_iccl1_023`, and `shop_iccl1_024` now use `order_is_cheapest_satisfying`, so valid/invalid examples were refreshed to reflect the true globally cheapest satisfying order.
- Optional coupon phrasing such as "use the site-wide coupon if it helps" no longer creates a hard evaluator obligation; only explicit coupon-usage tasks keep coupon checks.
- `_audit.solution_density` is now materialized into `shopping_tasks.yaml`, and `coverage_matrix.yaml` was regenerated to include the new optimality checks.
- Coupon-optimality failures now explain the true reachable `final_price` and
  coupon count from the shared `best_price_plan(...)` engine; several invalid
  examples therefore have approved `details` drift without changing pass/fail.

## 2026-04-20 coupon credit + property-scoped coupons

- `_run_leaf` now returns `(matched, total, msg)`; `total_points` per task is
  summed over leaves rather than equal to `len(top_level_checks)`. Non-weighted
  leaves still contribute 1 point each, but the new weighted predicate
  `order.coupons_optimal_count_credit` contributes `N` points where `N` is the
  coupon count of `best_price_plan` for the current basket + catalog state.
  Agent earns `min(applied_applicable_coupons, N)`.
- Shopping tasks 013/014/015/016/017/018 now include `coupons_optimal_count_credit`
  alongside `coupons_fully_applied`, so their snapshot `matched_points` and
  `total_points` baselines increased (and their fractional reward spreads).
  These drifts were explicitly requested: a failure to achieve optimal coupon
  usage is now a graded signal rather than a binary gate.
- Coupon c004 ("TechNova: any earbuds") migrated from
  `applicable_product_ids: [7, 10]` to `item_scope: {category_any: [wireless_earbuds,
  sport_earbuds]}`. The change fixes a latent catalog bug — pids 40/41 are
  also TechNova earbuds and now correctly receive the coupon — so any existing
  fixture/order that involved those SKUs will see a lower final price.
- `RuleTrigger` now has an optional `item_scope` field; `build_rulebundle` reads
  it from coupon JSON, and `shopping_properties._coupon_relevant` filters the
  basket through `item_satisfies(item, item_scope)`. Adding a future coupon
  that should apply by property (e.g., "any ANC headphone") should use
  `item_scope` rather than a product-id whitelist — enforced by
  `tests/test_legacy_residue.py::test_coupons_scope_is_property_based...`.

## 2026-04-20 open-set effect plugins (target × logic decomposition)

- **Motivation.** The four built-in `EffectKind` values (`SUBTRACT_FIXED`,
  `WAIVE_SHIPPING`, `THRESHOLD_SUBTRACT`, `APPLY_SHIPPING_FEE`) formed a
  closed set: any future promotion mechanic (percent-off, tiered, buy-M-get-N,
  item-scoped free-shipping…) would require editing `RuleBundle._apply_coupons`.
  That put the coupon-logic side of the architecture at odds with the
  already-open coupon-target side (`item_scope` + predicates).
- **Change.** A new registry module `cwb/ontology/effect_plugins.py` exposes
  `register_effect(name)`, `apply_effect(name, ctx, params)`, plus four
  built-in plugins: `percent_off`, `tiered_subtract`,
  `buy_m_get_n_cheapest_free`, `free_shipping_in_scope`. The framework
  clamps each plugin's `item_discount` to `[0, target_subtotal]` and coerces
  `waive_shop_shipping` to a `frozenset[int]`, so a buggy plugin cannot
  produce negative line items or negative final prices.
- **Wiring.** `EffectKind` gains a `PLUGIN` member; `RuleEffect` gains
  optional `plugin_name` / `plugin_params`. Coupons opt in via
  `effect_plugin: <name>` + `effect_params: {...}` in `coupons.json`; legacy
  `discount_type` coupons flow through the existing `SUBTRACT_FIXED` /
  `WAIVE_SHIPPING` paths unchanged. `build_rulebundle` validates the plugin
  name at bundle-build time so mis-typed config fails loudly, not at pricing
  time.
- **Impact on snapshots.** None. No existing coupon (c001–c042) was
  migrated to a plugin; all 42 stay on the legacy enum path and pricing for
  every current task is byte-identical. The snapshot baseline was not
  refreshed. `1399 → 1423` tests (+24 plugin-specific tests) and 0 regressions.
- **Extension recipe for future coupon types.** (1) Write a ~10-line
  `@register_effect("<name>") def _fn(ctx, params) -> EffectResult`, (2)
  author a coupon in `coupons.json` referencing it. No changes to the
  evaluator, the snapshot baseline, or the predicate registry are required.
  The "优惠对象" side is expressed through the existing `RuleTrigger`
  (`item_scope`, `applicable_shop_ids`, `min_spend`); the "优惠逻辑" side is
  expressed through the plugin.
