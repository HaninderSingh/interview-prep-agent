# 1. Picking Strategies

Picking is the step where the items on an order are collected from storage
and brought to packing.

| Strategy     | When it fits                              |
| ------------ | ----------------------------------------- |
| Single order | Low volume with many SKUs on each order   |
| Batch        | Many orders that share the same SKUs      |
| Zone         | Large floor with pickers assigned to areas|
| Wave         | Orders released together to match a truck |

## Batch picking tradeoffs

Batch picking cuts walking distance because one trip through the aisles
serves several orders at once. The cost is that nothing ships until the
whole batch is sorted, so a single problem item holds up every order in
the batch. Sorting also moves work downstream: pickers finish faster but
packing now has to separate a mixed tote into individual orders, which is
where most mis-ships come from. Batch sizes that look efficient on the
picking report often look expensive once rework at packing is counted.
The usual compromise is to cap batch size by order count rather than by
travel saving, so the sort step stays small enough to stay accurate.

# 2. Inventory Counting

Counting keeps recorded stock in line with what is physically on the shelf.

### Cycle count cadence

| Class | Count frequency    |
| ----- | ------------------ |
| A     | Every four weeks   |
| B     | Every twelve weeks |
| C     | Once a year        |

### Variance thresholds

| Measure         | Setting                     |
| --------------- | --------------------------- |
| Recount trigger | Variance above two units    |
| Escalation      | Variance above ten units    |
| Scanner model   | ZEBRA-7781 on the mezzanine |

# 3. Dock Scheduling

A dock appointment reserves a door and a crew for a carrier arrival.
Appointments that run long push every later arrival back, so the schedule
is built with a buffer between slots rather than back to back.
