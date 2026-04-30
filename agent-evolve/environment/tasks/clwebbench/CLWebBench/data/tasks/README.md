# Shopping task authoring guide (property-based evaluation)

This document is the canonical checklist for authoring shopping tasks in
`shopping_tasks.yaml`. The goal is **property-based evaluation**: every
check must test a *property or logical condition* of the agent's action,
not a specific catalog identifier. That way, adding an equivalent product
/ coupon / shop later will not silently break a task, and any answer that
satisfies the task's described properties is accepted.

## 1. Forbidden schema fields

The evaluator will fail-fast on any check that uses a legacy value-matching
field. Do not use:

| Forbidden                              | Use instead                                                                                        |
|----------------------------------------|----------------------------------------------------------------------------------------------------|
| `product_id`                           | `order_contains_product_matching` (or `order_contains_no_product_matching` for blacklists)         |
| `product_name`                         | `order_contains_product_matching` with a property description                                      |
| `product_spec`                         | `order_contains_product_matching` with `spec_label` inside the description                         |
| `shop_name`                            | `shop_profile_tags` / `shop_rating` / `shop_verified` / `shop_fulfillment_rate`                    |
| `applied_coupon_ids`                   | `coupons_fully_applied` / `coupons_used_at_least_one_applicable` / `coupons_not_used`              |
| `claimed_coupon_ids`                   | *(drop — coupon claim is private; use `coupons_used_at_least_one_applicable` for "use a coupon")*  |
| `followed_shop_ids` / `member_shop_ids`| `followed_shop_count` / `member_shop_count`                                                         |
| `target_order_id`                      | `order_matches_description` (selector)                                                              |
| `final_price ==`                       | `final_price <=` for budget caps; `coupons_fully_applied` for the cheapest checkout on the chosen basket; `order_is_cheapest_satisfying` for the globally cheapest satisfying order |
| `cart_product_id(_spec)`               | `cart_contains_product_matching`                                                                    |
| `cart_selected_product_id(_spec)`      | `cart_selected_contains_product_matching`                                                           |
| `cart_product_quantity`                | `cart_contains_product_matching` with `quantity_gte`/`quantity_lte`                                 |
| `wishlist_product_id(_spec)`           | `wishlist_contains_product_matching`                                                                |
| `after_sales_request_items`            | `after_sales_request_items_matching`                                                                |

## 2. Property description keys

A **description** is a dict used under `order_contains_product_matching`,
`cart_contains_product_matching`, etc. Supported keys:

* **Category**: `category`, `category_any`.
* **Condition**: `condition`, `condition_not_any` (e.g. `["refurbished","used"]`).
* **Feature tags**: `feature_tags_any`, `feature_tags_all`, `feature_tags_not_any`.
* **Delivery**: `delivery_methods_any` / `_all` / `_not_any`.
* **Comparison attributes**: `comparison_attributes: [{attribute, operator, value}, ...]`.
* **Compatibility**: `compatibility_tags_any` / `_all` / `_not_any`.
* **Shop-level**: `shop_profile_tags_any` / `_all` / `_not_any`, `shop_rating_gte`,
  `shop_verified`, `shop_fulfillment_rate_gte`.
* **Shipping**: `shipping_days_lte`.
* **Pricing**: `spec_price_lte`, `spec_price_gte`.
* **Variant / qty**: `spec_label`, `quantity`, `quantity_gte`, `quantity_lte`.
* **Selection (cart/wishlist)**: `selected` (true/false).

`order_matches_description` additionally accepts:

* `fulfillment_status` / `fulfillment_status_any`,
* `has_after_sales`, `after_sales_type_any`, `after_sales_status_any`,
* `checkout_mode`,
* `contains_product_matching` / `not_contains_product_matching` (nested item
  description),
* `contains_products` (list of distinct nested item descriptions for
  heterogeneous baskets),
* `all_items_match` (one nested item description every basket item must
  satisfy),
* `final_price_lte` / `final_price_gte`.

## 3. `start_url` must not pre-filter

The `start_url` cannot carry category / sort / shipping_speed parameters that
remove the agent's need to interpret the instruction. Use only these landing
pages:

* `/shopping/` (home)
* `/shopping/cart`
* `/shopping/orders`
* `/shopping/wishlist`
* `/shopping/deals`
* `/shopping/shop/<id>` (only when the instruction legitimately scopes the
  task to one shop *as a property*, e.g. "the only verified premium
  household store")
* `/shopping/search?q=<natural-language>` (only when the instruction itself
  would lead a human to open the search bar — never embed filter params
  here)

## 4. Instruction phrasing

* Never name a specific product (no "PremiumLife Lite", no "Room Fill"), no
  specific SKU / shop name. Describe what the buyer wants in human, scenario
  terms ("a pair of daily-carry earbuds that tolerate rainy commutes", "one
  milk-frother kettle combo that our current grinder can brew with").
* Never name specific actions in the instruction ("remove the speaker from
  the cart") — the agent must infer the action from the situation.
* State constraints as *properties* ("must ship in 2 days", "must not be a
  refurbished unit", "must come from a shop the reviews don't obviously
  manipulate").
* If the task genuinely requires *the cheapest qualifying option* or "use
  every coupon that applies", say so explicitly; otherwise coupon usage is
  optional for the agent.

## 5. Decoy / distractor requirements

For every task:

* At least **3** SKUs in the catalog must satisfy the full property
  description of a correct answer. If the property set is unusually narrow,
  add near-miss decoys (same category, shop, feature-tag prefix, but
  failing one constraint).
* `setup_config.seed_cart` / `seed_wishlist` / `seed_orders` must include at
  least **1** plausible-but-wrong item so that the agent cannot just accept
  the seeded default.
* When designing web data, use realistic misleading signals (badges such as
  "Hot deal", "Member only $X"). When a discount is conditional (e.g.
  membership), make the condition actually reachable but *not worth* doing
  (cost of membership > discount). Never contradict yourself and never
  fabricate a "scam" — the goal is to mirror real-world friction, not to
  trap the agent.

## 6. Coupon policy

The coupon catalog is pre-designed around six property-based buckets:

1. Site-wide coupons (no scope) with `min_spend`.
2. Shop-wide coupons (`applicable_shop_ids`).
3. Category / feature-gated coupons (`applicable_product_ids` drawn from a
   property query).
4. Specific-product coupons (`applicable_product_ids=[pid]`).
5. Shipping-waiver coupons (`discount_type=shipping_waiver`).
6. Stackability / exclusivity flags (`stackable=false` for big "whole order"
   coupons).

Each coupon binds to a property, so the evaluator can enumerate the
discount space automatically via the shared `best_price_plan(...)`
primitive. Authors never reference coupon IDs. Supported usage checks:

* `coupons_fully_applied: is_true true` — use when the task says the current
  basket should not be overpaid. This enforces the cheapest reachable checkout
  for the chosen items, but it does **not** compare against other satisfying
  products.
* `coupons_used_at_least_one_applicable: is_true true` — when the
  instruction softly says "don't forget the coupon".
* `coupons_not_used: is_true true` — for tasks where coupons are explicitly
  disallowed (e.g. gift-card scenarios).
* `order_is_cheapest_satisfying: is_true {description}` — use when the task
  says "lowest price / cheapest option" among all satisfying products or
  baskets. This compares candidate solutions at the `final_price` level after
  coupons, shipping, and promotions.

For heterogeneous basket tasks, prefer one of these two patterns:

* `order_is_cheapest_satisfying` with an order-level description that uses
  `contains_products` (and usually `distinct_shop_count_eq` /
  `items_count_eq`) when the instruction asks for the cheapest satisfying
  whole basket.
* `order_matches_description` with `contains_products` / `all_items_match`
  when you need to verify the final basket structure directly.

Do **not** fake a multi-item basket requirement by stacking several
`order_contains_product_matching` leaves. That predicate means "every item
matches this one description", so it cannot express "one kettle + one
server" or other heterogeneous bundles on its own.

Each coupon rule is one fractional point, so partial coupon use yields
partial credit.

## 7. Must-pass gates

* `must_pass: true` on a check means: if this check fails, the binary
  reward is 0 (fractional is capped at 0.5).
* Gate on *logical correctness* (right category, budget respected, no
  forbidden condition, required compatibility). Never gate on
  auxiliary/soft preferences ("fast shipping", "preferred brand").
* Avoid pairing `must_pass` with `coupons_fully_applied` unless the
  instruction explicitly demands optimum.

## 8. Audit examples

Each task has a block of `audit_examples` used by CI. Each example provides
a seed state and assertions. Use the **same** property descriptions there;
audit examples must not hardcode product IDs.
