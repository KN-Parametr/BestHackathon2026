# Active-vehicle ground truth

Run the annotation exporter in the evaluation README. Review original video
frames independently from YOLO outputs. Preserve the generated SHA-256 and
use zero-based decoded frame indices. Set `reviewed` to true only after
review. Each listed frame must be exhaustively reviewed for the vehicles in
scope. Vehicles may be ordinary, emergency with lights off, or emergency
with the warning lights active. Active spans include intervals between flashes.

- `frames` maps frame index strings to objects with a `vehicles` array.
- Each vehicle has a clip-local string `id`, booleans `emergency` and `active`,
  and optional `box` and `lightbar` rectangles as pixel `[x1, y1, x2, y2]`.
- `events` gives each onset's vehicle `id`, `first_flash_frame` and inclusive
  `end_frame` for the event observation window. Provide dense reviewed vehicle
  boxes throughout that window. Mark `left_censored: true` if the event began
  before the first viewable flash. Uncertain first flashes should be left out.
- Only files named after real clips and containing verified labels belong in
  this folder. The example is a schema illustration excluded from scoring.
