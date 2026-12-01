# Second-annotator guide: constraint labels

Thanks for helping. You will label about 24 grocery requests. We compare your labels with
the gold labels to report inter-annotator agreement (Cohen's κ) in the final report.

**Before you start**

- Work **alone**, and do **not** open `data/evaluation/test_prompts.json`, the benchmark
  results, or the build script. Your labels only count if you haven't seen the gold ones.
- Don't run any model on the prompts. Label from the text and this guide.
- Fill in `second_annotator_sheet.csv` (Excel, Numbers or Google Sheets are all fine;
  export back to CSV with the same columns). Leave the `item` and `prompt` columns alone.
- It takes about 20–30 minutes. If a prompt is truly unclear, make your best call and
  explain it in `comment`. Don't leave the row blank.

## What to fill in

| Column | What goes in it | Format |
|---|---|---|
| `category` | The one product category the request asks for | exactly one value from the list below |
| `dietary_tags` | Labels the product **must have** | values from the list, separated by `;`. Leave empty if none |
| `excluded_allergens` | Allergens the product **must not contain** | values from the list, separated by `;`. Leave empty if none |
| `max_price` | Price cap per item in dollars | a number like `4` or `5.50`. Leave empty if no cap |
| `quantity` | How many items/packs | a whole number. Leave empty for 1 |
| `comment` | Optional | free text |

### Allowed values

**Leaf categories:** `plant_milk`, `milk`, `yogurt`, `cheese`, `nut_butters`,
`breakfast_cereal`, `snack_bars`, `chips`, `crackers`, `cookies`, `chocolate_candy`,
`nuts_seeds`, `bread`, `rice_grains`, `pasta`, `pasta_sauce`, `soup`, `juice`, `coffee_tea`

**Group categories** (use only when the request is broad): `snacks`, `dairy`, `beverages`,
`pantry`, `breakfast`, `bakery`

**Dietary tags:** `gluten_free`, `organic`, `vegan`, `vegetarian`, `non_gmo`,
`lactose_free`, `kosher`, `no_added_sugar`, `fair_trade`

**Allergens:** `gluten`, `milk`, `eggs`, `peanuts`, `tree_nuts`, `soy`, `fish`, `shellfish`,
`sesame`, `mustard`, `celery`, `lupin`, `sulphites`

## Rules

1. **Label only what the request states.** Don't add constraints the user didn't ask for,
   even if they seem implied (for example, don't add `vegetarian` just because a request
   says `vegan`). Polite filler like "a good brand" or "any option" adds nothing.
2. **Category.** Pick the most specific category the request names.
   - "chocolate" → `chocolate_candy`, "cereal" → `breakfast_cereal`, "nut butter" or
     "peanut butter" → `nut_butters`, "tea" or "coffee" → `coffee_tea`,
     "rice", "quinoa" or "grains" → `rice_grains`.
   - Any plant-based or non-dairy milk ("oat milk", "almond milk", "milk alternative")
     → `plant_milk`. Plain "milk" → `milk`.
   - Use a group only for broad requests: "snacks" → `snacks`, "something to drink" →
     `beverages`, "something from the dairy aisle" → `dairy`, "pantry staples" → `pantry`.
3. **Tag or allergen?**
   - "gluten-free" → tag `gluten_free`. "no gluten", "without gluten", "can't contain
     gluten" → allergen `gluten`.
   - "lactose-free" → tag `lactose_free`. "no milk", "milk-free", "dairy-free" (when it
     describes a non-milk product) → allergen `milk`.
   - Any other "X-free", "free from X", "no X", "without X", "doesn't contain X", where X
     is an allergen → that allergen (e.g. "egg-free" → `eggs`, "sesame-free" → `sesame`).
   - "no added sugar" or "sugar-free" → tag `no_added_sugar`. "kosher-certified" → `kosher`.
     "fair-trade" → `fair_trade`. "non-GMO" → `non_gmo`.
   - "nut-free" or "no nuts" (unqualified) → **both** `peanuts` and `tree_nuts`.
     "no peanuts" → `peanuts` only; "no tree nuts" or "no almonds" → `tree_nuts` only.
4. **Price.** "under $X", "less than $X", "$X or less", "no more than $X", "within a $X
   budget" → `max_price` = X. "$X each" or "per pack" is still X (the cap is per item).
   Don't round: `2.50` stays `2.5`.
5. **Quantity.** Use the number of packs/loaves/cartons/bottles asked for ("two packs" →
   `2`). "a", "a bag of", "some", "one", or no number → leave empty (= 1).
6. **Impossible requests.** Some requests may ask for things that can't exist (e.g. a
   vegan cheese in a catalog with none). Label them exactly the same way. Feasibility is
   computed separately and isn't part of your job.

## Worked examples (not from the test set)

| Request | category | dietary_tags | excluded_allergens | max_price | quantity |
|---|---|---|---|---|---|
| Grab me three boxes of organic crackers without sesame. | `crackers` | `organic` | `sesame` | | `3` |
| Something gluten-free to drink, five bucks max. | `beverages` | `gluten_free` | | `5` | |
| An almond milk with no added sugar under $3.99 | `plant_milk` | `no_added_sugar` | | `3.99` | |
| A sunflower seed butter, nut-free, kosher please | `nut_butters` | `kosher` | `peanuts;tree_nuts` | | |
| A loaf of bread with no gluten and no eggs | `bread` | | `gluten;eggs` | | |

When you're done, send the CSV back. Please don't discuss individual prompts with the
team until scoring is finished.
