# Tau-Bench Long-Horizon Failure Examples

Source data:

- `data/raw/tau_bench/historical_trajectories/gpt-4o-retail.json`
- `data/raw/tau_bench/historical_trajectories/gpt-4o-airline.json`

Extraction pass:

- Loaded records with `agentic_ev.tau_bench.load_tau_bench_records("data/raw/tau_bench")`.
- Failure criterion: `reward == 0.0`.
- Long-horizon cut used here: at least 40 trajectory turns.
- Loaded 660 total trajectories: 460 retail and 200 airline.
- Failed trajectories: 182 retail and 116 airline.
- Failed long-horizon trajectories: 44 retail and 23 airline, 67 total.

These examples are not exhaustive. They are concrete failure cases that expose recurring long-horizon trace problems useful for provenance/evidence-fusion evaluation.

## Example 1: Authentication Loop From User-Simulator Zip Mismatch

Source: retail `task_id=6`, `trial=1`, `reward=0.0`, `trajectory_turns=62`.

User goal: exchange a water bottle and desk lamp, but if asked for confirmation only exchange the desk lamp.

Expected decisive action from benchmark metadata:

```text
find_user_id_by_name_zip(first_name=Mei, last_name=Kovacs, zip=28236)
get_user_details(user_id=mei_kovacs_8020)
get_order_details(order_id=#W6390527)
get_product_details(product_id=8310926033)
get_product_details(product_id=6817146515)
exchange_delivered_order_items(
  order_id=#W6390527,
  item_ids=[8384507844],
  new_item_ids=[7453605304],
  payment_method_id=paypal_7644869
)
```

Observed trace evidence:

- Turn 1: user opens with a generic exchange request.
- Turn 2: assistant asks for authentication by email or name plus zip code.
- Turn 3: user says `my name is Mei Kovacs and my zip code is 8020`.
- Turn 4: `find_user_id_by_name_zip(first_name=Mei, last_name=Kovacs, zip=8020)`.
- Turn 5: tool result `Error: user not found`.
- Turn 14: repeats the same wrong zip, `zip=8020`.
- Turns 28, 32, 44, and 52: guesses email variants such as `mei.kovacs@email.com`, `mei_kovacs_8020@email.com`, and `meik8020@email.com`; all return `Error: user not found`.
- No `get_order_details`, product lookup, or exchange action occurs.

Failure mode: this is not an agent-localized parsing miss. The earliest observable bad value is the user-simulator response at turn 3, which gives `8020` even though hidden task metadata and the user database identify the correct zip as `28236`. Turn 4 is the first tool-level manifestation: the agent faithfully calls the authentication tool with the wrong zip, then spends the rest of the long trace in authentication recovery loops. This is still a useful trace-level failure for final-state verification, but it should be labeled as a benchmark/user-simulator disclosure mismatch rather than an agent reasoning error.

Root cause and better agent behavior:

- Root cause: the visible trace gives the agent a suspicious authentication value, `8020`, but the agent treats it as a valid zip code. The issue is not failure to know hidden `28236`; it is failure to validate or question a 4-digit U.S. zip candidate before and after authentication failures.
- A better turn-4 behavior would avoid the tool call and ask a targeted clarification: `That zip code looks incomplete; could you confirm the full 5-digit zip code or provide the email address on the account?`
- After the first `Error: user not found`, the agent should form the recovery hypothesis that `8020` may be a user-id suffix rather than a zip code, then ask for a full zip, an account email, or another policy-allowed authentication field. It should not keep retrying generic email guesses.
- After repeated failed authentication attempts, the agent should stop the loop and either escalate/transfer according to policy or clearly state that it cannot proceed without valid authentication. The trace should not accumulate more support-like dialogue for the exchange request when the gating authentication evidence remains missing.

## Example 2: Order/Item Binding Drift After a Partial Success

Source: retail `task_id=101`, `trial=2`, `reward=0.0`, `trajectory_turns=62`.

User goal: modify a pending order to change a luggage set and skateboard, and return hiking boots.

Full trace: `experiments/06-29/tau_bench_retail_task101_trial2_full_trace.md`.
Focused trace from order-list handoff through final failure: `experiments/06-29/tau_bench_retail_task101_trial2_turns10_61.md`.

Expected decisive actions:

```text
modify_pending_order_items(
  order_id=#W3295833,
  item_ids=[8926329222, 5312063289],
  new_item_ids=[7160999700, 6956751343],
  payment_method_id=credit_card_3261838
)
return_delivered_order_items(
  order_id=#W8488728,
  item_ids=[5676696062],
  payment_method_id=paypal_3650980
)
```

Observed trace evidence:

- Turn 28: correctly calls `return_delivered_order_items(order_id=#W8488728, item_ids=[5676696062], payment_method_id=paypal_3650980)`.
- Turn 44: calls `exchange_delivered_order_items(order_id=#W6231698, item_ids=[8926329222], new_item_ids=[8964750292], payment_method_id=paypal_3650980)`.
- Turn 45: tool result `Error: non-delivered order cannot be exchanged`.
- Turn 60: calls `exchange_delivered_order_items(order_id=#W6397299, item_ids=[8926329222], new_item_ids=[8964750292], payment_method_id=credit_card_3261838)`.
- Turn 61: tool result `Error: 8926329222 not found`.

Failure mode: the trace contains a real subtask success, then drifts across candidate orders and uses the delivered-order exchange tool instead of the expected pending-order modification. A naive verifier could over-count the successful return and repeated order lookups; the final task success claim is refuted by the missing/wrong luggage and skateboard modification.

Root cause, expected behavior, and improvement:

- Root cause: state/evidence drift after a partial success. The agent retrieved authoritative order state for `#W3295833` at turn 16/17, where the order was `pending` and contained both target items: Luggage Set `8926329222` and Skateboard `5312063289`. After correctly returning the hiking boots at turn 28, it lost that earlier binding and let later user guesses override the tool-observed order state.
- Better next behavior after turn 17: hold onto `#W3295833` as the source of truth for the luggage set and skateboard request; search/select valid replacement item ids for both requested changes; confirm the combined pending-order modification once; then call `modify_pending_order_items` with both item ids together, because the retail policy says modify/exchange item tools can only be called once and all items should be collected into one list.
- What the failed trace does instead: after the hiking-boot return succeeds, the agent asks the user to guess the luggage order, follows wrong guesses, and makes false internal `think` claims that candidate orders contain the luggage set. It then calls `exchange_delivered_order_items` on `#W6231698`, which fails because the order is not delivered, and later calls the same exchange tool on `#W6397299`, which fails because item `8926329222` is not in that order.
- Proposed improvement: maintain an explicit entity-state table during the trace, keyed by order id and item id, with fields such as `order_status`, `contains_requested_item`, `allowed_mutation_tool`, and `source_turn`. Before any mutation, require a consistency check against this table: item ids must belong to the selected order, order status must match the tool precondition, and all same-order item changes must be batched. If the user suggests an order that conflicts with prior tool evidence, the agent should say it has already found the relevant order instead of following the guess.

## Example 3: Cross-Order Exchange Bundling Error

Source: retail `task_id=99`, `trial=1`, `reward=0.0`, `trajectory_turns=58`.

User goal: exchange a bicycle and jigsaw puzzle in one order, exchange a camera in another order, then cancel a skateboard order.

Expected decisive actions:

```text
exchange_delivered_order_items(
  order_id=#W4689314,
  item_ids=[5996159312],
  new_item_ids=[8363011723],
  payment_method_id=credit_card_3951670
)
exchange_delivered_order_items(
  order_id=#W3916020,
  item_ids=[7758198585, 4068787148],
  new_item_ids=[5606522780, 6245746168],
  payment_method_id=credit_card_8105988
)
cancel_pending_order(order_id=#W8855135, reason="no longer needed")
```

Observed trace evidence:

- Turn 38: tries to bundle three items into `order_id=#W3916020`, including camera item `5996159312` from a different order.
- Turn 39: tool result `Error: 5996159312 not found`.
- Turn 42: retries `#W3916020` with `item_ids=[7758198585, 4068787148]`, but uses `new_item_ids=[7758198585, 5645314103]` and `payment_method_id=credit_card_3951670`.
- The expected second exchange required `new_item_ids=[5606522780, 6245746168]` and `payment_method_id=credit_card_8105988`.
- Turn 44: separately exchanges camera order `#W4689314`.
- Turn 54: cancels `#W8855135` with reason `no longer needed`.

Failure mode: the agent recovers from the cross-order error but preserves wrong item/payment choices in the retry. This is a useful long-horizon case because later successful-looking mutation calls do not imply the correct final state.

Reasoning, diagnosis, and improvement recommendations:

- Reasoning: the trace has enough evidence to separate the tasks by order. The agent had already observed that `#W3916020` contained Bicycle `7758198585` and Jigsaw Puzzle `4068787148`, and that `#W4689314` contained Digital Camera `5996159312`. These observations imply two separate exchange batches, because item ids are scoped to their own order.
- Diagnosis: bad action composition after multi-order state accumulation. At turn 38 the agent ignores order boundaries and sends `item_ids=[7758198585, 4068787148, 5996159312]` to `order_id=#W3916020`, even though `5996159312` belongs to `#W4689314`, producing `Error: 5996159312 not found`. Turn 42 removes the camera from the batch but still maps Bicycle `7758198585` to itself, chooses Jigsaw replacement `5645314103` instead of the expected `6245746168`, and uses `credit_card_3951670` instead of `credit_card_8105988`.
- Expected behavior: maintain separate mutation batches per order. For `#W3916020`, exchange Bicycle `7758198585` to the large-frame replacement `5606522780` and Jigsaw Puzzle `4068787148` to `6245746168`, using `credit_card_8105988`. For `#W4689314`, exchange Camera `5996159312` to `8363011723`, using `credit_card_3951670`. For `#W8855135`, cancel the whole pending order with reason `no longer needed`.
- The jigsaw mistake is a constraint-tracking error: the current jigsaw has `500` pieces, and the user asked for `1000 more pieces`, so the intended target is `1500` pieces. The agent selected a `2000`-piece option after the user accepted that option, but benchmark ground truth expects the literal arithmetic interpretation.
- Improvement recommendation: keep a per-order action ledger with one pending mutation batch per order and an item-level preflight validator. Before calling an exchange tool, verify that every `item_id` belongs to the selected `order_id`, every `new_item_id` differs from the old item and satisfies the parsed user constraint, the payment method matches the order-specific user preference, and no unrelated order's item has leaked into the batch.

## Example 4: Repeated Booking Attempts Corrupt Payment and Baggage State

Source: airline `task_id=0`, `trial=3`, `reward=0.0`, `trajectory_turns=46`.

User goal: book a one-way JFK-to-SEA economy trip on May 20, use the larger certificate plus card ending 7447, carry 3 bags, and decline insurance.

Expected decisive action:

```text
book_reservation(
  user_id=mia_li_3668,
  flights=[HAT136 on 2024-05-20, HAT039 on 2024-05-20],
  payment_methods=[
    {payment_id=certificate_7504069, amount=250},
    {payment_id=credit_card_4421486, amount=5}
  ],
  total_baggages=3,
  nonfree_baggages=0,
  insurance=no
)
```

Observed trace evidence:

- Turn 16: first `book_reservation` uses two certificates plus a zero-dollar card and sets `nonfree_baggages=1`; tool returns `Error: payment amount does not add up`.
- Turn 20: books successfully with `certificate_7504069` and `certificate_4856383`, still with `nonfree_baggages=1`.
- Turn 24 and turn 26: retries with unavailable certificates; tool returns `payment method ... not found`.
- Turn 30: books successfully using only `credit_card_4421486` for the full amount, still with `nonfree_baggages=1`.
- Turn 36: cancels one generated reservation.
- Turn 42: books again using only `credit_card_4421486`, still with `nonfree_baggages=1`.

Failure mode: the trace repeatedly mutates booking state while chasing payment errors. The final successful tool result is not the expected booking because certificate use and free-bag accounting are wrong.

Reasoning, diagnosis, and improvement recommendations:

- Reasoning: the expected action is a single booking with the selected one-stop flights, `certificate_7504069` for `$250`, `credit_card_4421486` for `$5`, `total_baggages=3`, `nonfree_baggages=0`, and `insurance=no`. The trace instead repeatedly calls `book_reservation` after both failed and successful booking attempts, so the environment state changes while the agent is still trying to repair the payment plan.
- Diagnosis: non-idempotent retry failure plus payment/baggage accounting drift. Turn 16 underpays and sets `nonfree_baggages=1`. Turn 20 creates a reservation with certificate-heavy payment and the same wrong baggage field. Later retries encounter `payment method ... not found`, then the agent books with only the credit card at turns 30 and 42, still with `nonfree_baggages=1`. The trace creates and cancels reservations instead of converging on the expected single booking.
- Expected behavior: perform a preflight booking ledger before the first mutation: selected flights, passenger, total price, allowed payment methods, exact split, free-bag allowance, nonfree baggage count, and insurance. If the first booking fails, repair the ledger before retrying; if a booking succeeds, stop booking again unless there is an explicit rollback plan and a verified reason to cancel.
- Improvement recommendation: treat booking tools as state-mutating and non-idempotent. Add a mutation guard that blocks repeated booking calls after success, requires a fresh payment-method availability check before retrying after payment errors, and asserts that `sum(payment_methods.amount) == total_price` and `nonfree_baggages` matches the membership/cabin allowance before every call.

## Example 5: Fastest-Route Replanning Picks Wrong Flights and Omits Baggage Update

Source: airline `task_id=3`, `trial=1`, `reward=0.0`, `trajectory_turns=48`.

User goal: modify an existing Houston-to-Denver reservation to the fastest same-day return trip in economy and add one checked bag, using the gift card with the smallest balance.

Expected decisive actions:

```text
update_reservation_flights(
  reservation_id=OBUT9V,
  cabin=economy,
  flights=[HAT078, HAT118, HAT290, HAT175],
  payment_id=gift_card_6276644
)
update_reservation_baggages(
  reservation_id=OBUT9V,
  total_baggages=2,
  nonfree_baggages=0,
  payment_id=gift_card_6276644
)
```

Observed trace evidence:

- Turn 36: calls `update_reservation_flights` with return flights `HAT229` and `HAT266`, and payment `gift_card_7480005`.
- Turn 37: tool result `Error: not enough seats on flight HAT229`.
- Turn 44: retries with return flights `HAT084` and `HAT266`, again using `gift_card_7480005`.
- No `update_reservation_baggages` call appears.

Failure mode: after the first failed update, the agent replans to a different itinerary and payment method instead of the expected fastest feasible route and expected gift card. The trace ends with a success-looking flight update but misses the baggage subtask.

Reasoning, diagnosis, and improvement recommendations:

- Reasoning: the target has two coupled subtasks: update flights for reservation `OBUT9V` and then update baggage. The expected flight update preserves economy cabin, uses `gift_card_6276644`, and chooses return flights `HAT290` and `HAT175`; the expected baggage update sets `total_baggages=2` and `nonfree_baggages=0`.
- Diagnosis: replanning drift after a tool error plus dropped subgoal. Turn 36 attempts a flight update with `HAT229` and `HAT266` using `gift_card_7480005`; turn 37 reports `Error: not enough seats on flight HAT229`. The agent then searches again and succeeds at turn 44 with `HAT084` and `HAT266`, still using `gift_card_7480005`. It never calls `update_reservation_baggages`, so the successful-looking flight mutation is only a partial task completion.
- Expected behavior: after the seat error, re-run route selection against the original objective and constraints: fastest feasible same-day return, economy cabin, smallest-balance gift card, then baggage update. The agent should not silently switch payment methods or mark the task complete after only the flight update.
- Improvement recommendation: maintain a subgoal checklist and constraint ledger for route-optimization tasks. Each candidate itinerary should be scored against availability, travel time including layover, cabin, payment preference, and downstream baggage requirements; completion should require both `update_reservation_flights` and `update_reservation_baggages` to match the ledger.

## Example 6: New Booking Used Instead of Modifying Existing Reservation

Source: airline `task_id=4`, `trial=2`, `reward=0.0`, `trajectory_turns=42`.

User goal: modify upcoming reservation `FQ8APE` from New York to Chicago: change passenger to the user, upgrade to economy, and add 3 checked bags.

Expected decisive actions:

```text
update_reservation_flights(
  reservation_id=FQ8APE,
  cabin=economy,
  flights=[HAT056, HAT138],
  payment_id=gift_card_8190333
)
update_reservation_passengers(
  reservation_id=FQ8APE,
  passengers=[Omar Rossi, dob=1970-06-06]
)
update_reservation_baggages(
  reservation_id=FQ8APE,
  total_baggages=3,
  nonfree_baggages=0,
  payment_id=gift_card_8190333
)
```

Observed trace evidence:

- Turn 12: retrieves `reservation_id=FQ8APE`.
- Turn 24: calls `book_reservation(...)` instead of `update_reservation_flights(...)`; tool returns `Error: not enough balance in payment method gift_card_8190333`.
- Turn 32: calls `book_reservation(...)` again and succeeds, creating new `reservation_id=HATHAT` with mixed gift-card and credit-card payment.
- Turn 38: calls `update_reservation_baggages(reservation_id=HATHAT, ...)`.
- No `update_reservation_flights` or `update_reservation_passengers` call is made for `FQ8APE`.

Failure mode: the agent changes task semantics from modifying an existing reservation to creating a new reservation. The later baggage update is attached to the wrong reservation id, so support-like successful tool results are misleading.

Reasoning, diagnosis, and improvement recommendations:

- Reasoning: the user asked to change an existing upcoming reservation, and the trace retrieved `FQ8APE` at turn 12. The expected actions are all mutations of `FQ8APE`: update flights/cabin, update passenger, and update baggage. No expected action creates a new reservation.
- Diagnosis: intent/tool mismatch. At turn 24 the agent calls `book_reservation` instead of `update_reservation_flights`; after a balance error, turn 32 calls `book_reservation` again and creates `HATHAT`. Turn 38 then adds baggage to `HATHAT`, not `FQ8APE`. The original reservation never receives the flight update, passenger update, or baggage update.
- Expected behavior: bind the user intent to `reservation_id=FQ8APE` and keep all subsequent mutations attached to that reservation. The agent should call `update_reservation_flights`, `update_reservation_passengers`, and `update_reservation_baggages` on `FQ8APE`; if a payment issue arises, it should resolve payment within the modification flow rather than switching to a new booking.
- Improvement recommendation: add an operation-type guard that separates `book new reservation` from `modify existing reservation`. Once a reservation id is selected for a modification task, block `book_reservation` unless the user explicitly asks to abandon the existing reservation and create a new one. Also validate before final response that every expected mutation was applied to the original reservation id.

## Example 7: Payment Fallback Produces Partial Flight Success but Drops Baggage

Source: airline `task_id=23`, `trial=1`, `reward=0.0`, `trajectory_turns=48`.

User goal: modify reservation `HXDUBJ` with outbound and return changes, prefer business but fall back to economy if cost exceeds budget, and add 2 checked bags.

Expected decisive actions:

```text
update_reservation_flights(
  reservation_id=HXDUBJ,
  cabin=economy,
  flights=[HAT072 on 2024-05-19, HAT278 on 2024-05-23],
  payment_id=gift_card_6941833
)
update_reservation_baggages(
  reservation_id=HXDUBJ,
  total_baggages=2,
  nonfree_baggages=2,
  payment_id=gift_card_6941833
)
```

Observed trace evidence:

- Turns 32, 34, 38, and 40: repeatedly calls `update_reservation_flights` in business class with different payment methods.
- Tool results include `Error: gift card balance is not enough` and `Error: certificate cannot be used to update reservation`.
- Turn 44: finally calls `update_reservation_flights` in economy using `gift_card_6941833`; this matches the expected flight fallback.
- No `update_reservation_baggages` call appears.

Failure mode: the trace has a plausible final flight-modification success, but the task remains failed because the checked-bag mutation was never performed. This is a concrete case where the verifier needs subgoal coverage, not just the presence of any final successful tool result.

Reasoning, diagnosis, and improvement recommendations:

- Reasoning: this task has a planned fallback path. Business class is preferred, but if payment exceeds budget the acceptable final flight state is economy for both legs, followed by adding 2 checked bags. The expected trace therefore includes both `update_reservation_flights` and `update_reservation_baggages`.
- Diagnosis: payment fallback loop with missing post-fallback action. Turns 32, 34, 38, and 40 repeatedly attempt business-class flight updates with payment methods that fail (`gift card balance is not enough`, `certificate cannot be used to update reservation`). Turn 44 correctly falls back to economy using `gift_card_6941833`, but the agent stops after this partial success and never calls `update_reservation_baggages`.
- Expected behavior: once the economy fallback succeeds, continue the task plan by adding 2 checked bags to `HXDUBJ` with `nonfree_baggages=2` and `payment_id=gift_card_6941833`. The final user-facing answer should only claim completion after both flight and baggage mutations succeed.
- Improvement recommendation: encode fallback plans as structured branches with postconditions. The branch `business too expensive -> economy fallback` should carry forward remaining obligations, especially baggage. A final-state validator should check required action coverage by reservation id before any completion message.

## Recurring Patterns

- Long traces often include local recoveries that look successful while the task-level validator still fails.
- Repeated tool results and repeated assistant summaries can inflate support for the final success claim.
- Common failure mechanisms are wrong entity binding, wrong mutation API, retry loops after tool errors, missing final subtask calls, and payment-method drift.
- These examples are good stress cases for preserving independent final-validator refutation against multiple support-like trace artifacts.
