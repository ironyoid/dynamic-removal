#let ex = "../figures/"
#let netblue = rgb("#2a78d6")

#set document(title: "Removing People and Vehicles from Lidar Maps of Robot Dogs")
#set page(paper: "a4", margin: (top: 2cm, bottom: 2cm, left: 2.5cm, right: 1.5cm),
  footer: context { if counter(page).get().first() > 1 { align(center, text(size: 10pt, counter(page).display())) } })

#set text(font: "Liberation Serif", size: 12pt, lang: "en", hyphenate: false)
#set par(leading: 0.8em, spacing: 1.1em, justify: true)
#show table: set par(justify: false)
#show figure.caption: set par(justify: false)
#set enum(indent: 0.4em, body-indent: 0.6em, spacing: 0.9em)
#set heading(numbering: (..n) => {
  let p = n.pos()
  if p.len() == 1 { numbering("1.", ..p) } else { numbering("1.1", ..p) }
})
#show heading.where(level: 1): it => {
  if it.numbering != none and it.at("label", default: none) != <outputs> { pagebreak(weak: true) }
  set text(size: 14pt)
  block(above: 1.8em, below: 1em, it)
}
#show heading.where(level: 2): it => { set text(size: 12pt); block(above: 1.5em, below: 0.9em, it) }
#set figure.caption(separator: [. ])
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(size: 11pt)
  if it.kind == table { strong(it) } else { it }
}
#show figure: set block(above: 1.3em, below: 1.3em)
#set place(clearance: 1.6em)

#set table(stroke: none)
#let rule = table.hline(stroke: 0.5pt)
#let ttable(columns, align, header, ..cells) = table(
  columns: columns, align: align,
  inset: (x: 6pt, y: 4.5pt),
  rule,
  table.header(..header.map(h => text(size: 11pt, weight: "bold", h))),
  rule,
  ..cells.pos().map(c => text(size: 11pt, c)),
  rule,
)

#let sub(body) = block(sticky: true, above: 1.4em, below: 0.8em, strong(body))

#align(center)[
  Federal State Autonomous Educational Institution \
  of Higher Education \
  *"National Research University 'Higher School of Economics'"*
  #v(0.8em)
  Faculty of Computer Science \
  Master's Programme in Machine Learning and Data Science \
  Master of Science
  #v(3.5em)
  #text(size: 14pt, weight: "bold")[REPORT] \
  on Project Internship
  #v(0.6em)
  #text(size: 13pt, weight: "bold")[Removing People and Vehicles from Lidar Maps of Robot Dogs]
]
#v(4em)
#grid(columns: (5.5cm, 1fr), row-gutter: 1.1em,
  [*Completed by:*], [Nikita Pichugin, group ИИКЗ-2],
  [], [\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ (signature)],
  [*Reviewed by:*], [Gleb Neshchetkin, tutor
    #block(above: 0.5em, par(justify: false, text(size: 11pt, hyphenate: false)[Senior Lecturer, Department of Applied Mathematics and Informatics, Faculty of Informatics, Mathematics and Computer Science]))],
  [], [\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ (signature and date)],
)
#v(4em)
#align(center)[Project grade: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_]
#v(1fr)
#align(center)[Moscow, 2026]

#heading(outlined: false)[Contents]
#outline(title: none, depth: 2, indent: 1.5em)

= General Description of the Project

Type of project: Applied research

Project workplace: Robotics Lab, Sber

At the Robotics Lab we use Deep Robotics M20 Pro robot dogs to build 3D street maps. The robots use the maps to locate themselves and plan their routes. My task was to remove people and vehicles from the maps after each walk.

When a pedestrian crosses the street, the lidar sees them in a different place in each scan. Merging the scans leaves a trail of points across the road. Several trails run through the middle of the map on the left in @fig-map.

#figure(
  image("../figures/before_after.jpg", width: 100%),
  caption: [The same street before and after cleaning],
) <fig-map>

My first idea was to look for motion in the lidar scans. That works for a car driving down the street. A parked car, though, can stay at the kerb for the whole recording and be gone by the time the robot comes back.

I used two neural networks. MapMOS detects motion in the lidar scans. Mask~R‑CNN recognises people and vehicles in the camera images, so it can also pick up a parked car or a person waiting to cross the road.

#figure(
  box(width: 92%, grid(columns: 2, gutter: 8pt,
    image(ex + "standing.jpg", width: 100%), image(ex + "standing_dusk.jpg", width: 100%))),
  caption: [Standing pedestrians in daylight and at dusk],
) <fig-light>

I overlaid the lidar points on the photos in @fig-light. In daylight, Mask~R‑CNN detected the person on the left and my program removed the blue points. At dusk, the network missed the person on the right. They stood still, so the lidar missed them too. The orange points stayed in the map.

= Main Body

== Test results

I had 24 one-minute recordings from four robots. I used 15 to train MapMOS and two for validation. From each of the remaining seven I took a ten-second clip and labelled five scans by hand.

Across the 35 scans, I labelled 20,702 points on people and vehicles. My program removed 91.6~% of those points. It also removed 0.6~% of the background points by mistake.

#sub[What the cameras added]

About two thirds of the points I wanted to remove came from people and vehicles that stayed still. I scored each method twice. The first set of scores in @tab-compare ignores stationary people and vehicles. The second includes them.

#let pr(..c) = c.pos().map(x => text(size: 10.5pt, x))
#figure(
  table(columns: (1fr, 1.35cm, 1.35cm, 1.35cm, 1.9cm, 1.35cm, 1.35cm), align: (left, right, right, right, right, right, right),
    inset: (x: 5pt, y: 4.5pt),
    rule,
    table.header(
      table.cell(rowspan: 2, align: left + bottom, text(size: 10.5pt, weight: "bold")[Method]),
      table.cell(colspan: 3, align: center, text(size: 10.5pt, weight: "bold")[Moving objects only]),
      table.cell(colspan: 3, align: center, text(size: 10.5pt, weight: "bold")[All people and vehicles]),
      ..([P], [R], [IoU], [P], [R], [IoU]).map(h => text(size: 10.5pt, weight: "bold", h)),
    ),
    rule,
    ..pr([DUFOMap @dufomap], [25.1], [76.0], [23.2], [27.4], [28.7], [16.3]),
    ..pr([Surface normal filter], [42.1], [67.7], [35.1], [43.9], [24.3], [18.6]),
    ..pr([MapMOS @mapmos, original weights], [57.1], [64.7], [43.5], [57.1], [21.6], [18.6]),
    ..pr([MapMOS after fine-tuning], [71.2], [76.1], [58.2], [71.2], [25.5], [23.1]),
    ..pr([DUFOMap and normal filter with tracking], [81.3], [62.1], [54.3], [81.3], [20.7], [19.8]),
    ..pr([Lidar only, with tracking and MapMOS], [68.9], [86.1], [*62.0*], [68.9], [28.9], [25.6]),
    ..pr([Camera masks applied to tracks], [58.3], [35.7], [28.4], [88.8], [67.6], [62.3]),
    ..pr([*Lidar and cameras together*], [59.1], [89.5], [55.3], [81.6], [91.6], [*75.9*]),
    rule,
  ),
  caption: [Point-level results in percent. P = precision, R = recall],
) <tab-compare>

Lidar alone gave the best IoU on moving objects. For the full task, the combination of lidar and cameras worked best. The cameras did introduce some mistakes. In one recording, a thin tree in front of a bus fell inside the bus outline in the image. The program removed the tree along with the bus.

#sub[Fine-tuning MapMOS]

The original MapMOS model marked parts of a metal fence as moving. After I fine-tuned it on our recordings, the fence stayed in the map. Tested on its own, MapMOS gained 14.7 percentage points of IoU on moving objects.

I then tried replacing MapMOS with the motion labels from my tracker while keeping the camera step. The IoU for all people and vehicles fell by just 0.2 percentage points, to 75.7~%.

#pagebreak()
== Methods and technologies <sec-methods>

Each robot has two RoboSense RS-Airy lidars and four ZED X One fisheye cameras. I processed the recordings offline, using ten scans per second from each lidar and five frames per second from each camera. @fig-flow shows how the two parts of the program fit together.

#let bw = 2.25cm
#let bh = 0.8cm
#let dgrey = rgb("#646c78")
#let node(x, y, title, net: false, input: false) = place(dx: x, dy: y, box(width: bw, height: bh, radius: 3pt, inset: 2pt,
  fill: if input { white } else { rgb("#f1f3f6") },
  stroke: if net { 1.1pt + netblue } else if input { (paint: dgrey, thickness: 0.6pt, dash: "dashed") } else { 0.5pt + rgb("#cfd5dd") },
  align(center + horizon, text(size: 8.5pt, weight: "medium", title))))
#let seg(x1, y1, x2, y2) = place(line(start: (x1, y1), end: (x2, y2), stroke: 0.7pt + dgrey))
#let head(x, y, dir) = {
  let a = 4.5pt
  let b = 2.6pt
  if dir == "right" { place(dx: x - a, dy: y - b, polygon(fill: dgrey, (0pt, 0pt), (a, b), (0pt, 2 * b))) }
  else if dir == "down" { place(dx: x - b, dy: y - a, polygon(fill: dgrey, (0pt, 0pt), (2 * b, 0pt), (b, a))) }
  else { place(dx: x - b, dy: y, polygon(fill: dgrey, (b, 0pt), (0pt, a), (2 * b, a))) }
}
#figure(
  block(width: 15.85cm, height: 3.3cm, {
    set text(font: "Roboto", hyphenate: false)
    set par(justify: false, leading: 0.4em)
    let step = bw + 0.4cm
    let r1 = 0.45cm
    let r2 = 2.45cm
    let r6 = 1.45cm
    let mid = bh / 2
    let x6 = 10.9cm
    let x7 = 13.6cm
    place(dx: 0cm, dy: 0cm, text(size: 8pt, fill: dgrey)[Lidar])
    place(dx: 0cm, dy: 2.0cm, text(size: 8pt, fill: dgrey)[Cameras])
    node(0 * step, r1, [1 Align scans])
    node(1 * step, r1, [2 Find motion])
    node(2 * step, r1, [3 Track objects])
    node(3 * step, r1, [4 MapMOS], net: true)
    node(1 * step, r2, [Photos], input: true)
    node(2 * step, r2, [5 Mask R-CNN], net: true)
    node(x6, r6, [6 Low points])
    node(x7, r6, [7 Save maps])
    for k in (0, 1, 2) { seg(k * step + bw, r1 + mid, (k + 1) * step, r1 + mid); head((k + 1) * step, r1 + mid, "right") }
    seg(step + bw, r2 + mid, 2 * step, r2 + mid); head(2 * step, r2 + mid, "right")
    let cx = 2 * step + bw / 2
    seg(cx, r1 + bh, cx, r2); head(cx, r2, "down")
    let c6 = x6 + bw / 2
    seg(3 * step + bw, r1 + mid, c6, r1 + mid); seg(c6, r1 + mid, c6, r6); head(c6, r6, "down")
    seg(2 * step + bw, r2 + mid, c6, r2 + mid); seg(c6, r2 + mid, c6, r6 + bh); head(c6, r6 + bh, "up")
    seg(x6 + bw, r6 + mid, x7, r6 + mid); head(x7, r6 + mid, "right")
  }),
  caption: [The seven steps. Blue outlines mark the two neural networks.],
) <fig-flow>

+ The robot moves during a scan. To line up the front and rear scans, I used the robot's position and orientation at the instant each point was measured.

+ DUFOMap @dufomap and a surface normal filter each marked points that might be moving.

+ I grouped nearby points with DBSCAN @dbscan and matched the groups across scans to form tracks. I used the filter votes and the distance each group travelled to label the tracks automatically. I left uncertain tracks out of training.

+ I fine-tuned MapMOS @mapmos on the labels from step 3. I marked each point the network classified as moving. If these points made up at least 30~% of a track, I marked the whole track for removal.

+ Mask R-CNN @maskrcnn with COCO weights @coco outlined people and vehicles in each image. I projected the lidar tracks onto the images using the fisheye camera model @kb. For each track visible in at least two images, I checked what fraction of its points fell inside the outlines. If the average was above 50~%, I marked the track for removal.

+ I combined the two sets of detections and checked for points on shoes and wheels. I added points 10--20~cm above the ground if they were within 30~cm horizontally of a marked point higher up in the same scan.

+ The program writes two files. I can open the removed points alongside the cleaned map to check what was lost.

#sub[Training and runtime]

I prepared 2,386 training samples from the automatically labelled scans. I trained for 15 epochs and kept the model with the best validation IoU. I also used the validation recordings to choose the 30~% threshold in step 4.

I used Python, PyTorch and MinkowskiEngine @minkowski. On my laptop with an RTX 4080, processing a one-minute recording took about four minutes.

#pagebreak()
== My role

This was an individual project. I wrote the tracker and the code that combines the lidar and camera results to clean the maps. I also prepared the training data, fine-tuned MapMOS and tested the methods in @tab-compare.

I used existing implementations of both motion filters and both networks. I had already estimated the robot trajectories and corrected the camera alignment in my calibration project, so I reused those results here.

== Changes and difficulties

#sub[A tracking mistake]

In one recording my program marked a folded umbrella as moving. The tracker had switched from the umbrella to a moving object and given both the same label. I changed the code to check each second of a track separately and skip uncertain parts during training.

#sub[The row of points under a parked car]

When grouping objects, I ignored the lowest 20~cm above the road. This kept the ground out of the clusters but left a row of points along the bottom of parked cars.

I already had a rule for removing points near the ground under moving objects. I extended it to objects detected by the cameras. The orange row under the car in @fig-wheels almost disappeared, and the overall IoU rose from 71.7~% to 75.9~%.

#figure(
  box(width: 85%, grid(columns: 2, gutter: 8pt,
    image(ex + "feet_cars_before.jpg", width: 100%), image(ex + "feet_cars_after.jpg", width: 100%))),
  caption: [Parked car before and after the change. Blue points were removed. Orange points remained.],
) <fig-wheels>

= Conclusion

If I had tested only moving objects, I would have chosen the lidar-only version. Yet that version missed over 70~% of the points I wanted to remove. I originally planned to use the cameras just to prepare training labels. In the end I used them to clean every recording.

One case I still need to solve is a pedestrian close to a wall. In one recording my tracker grouped the two together. Most of the points belonged to the wall, so part of the person stayed in the map. I would try using the person's outline in the image to split the group before deciding which points to remove.

= Project Results <outputs>

For each of the 24 recordings I saved the cleaned map in `map_clean.ply` and the points I removed in `map_removed.ply`. The two files can be opened together in CloudCompare.

I also saved the fine-tuned MapMOS weights, the test labels and the scripts for repeating the comparison. The slides show examples from the recordings.

The source code is in the `dynamic-removal/` folder. Appendix A lists the main scripts.

#heading(numbering: none)[References]
#[
  #set text(size: 11pt)
  #bibliography("refs.yml", title: none, style: "ieee")
]

= Appendices

#heading(level: 2, numbering: none)[Appendix A. Main scripts]

#ttable((auto, 1fr), (left, left), ([Script], [Purpose]),
  [`pipeline/prepare.py`], [Align scans and estimate ground height],
  [`pipeline/motion.py`], [Run the two motion filters],
  [`pipeline/track.py`], [Track clusters and label them for training],
  [`network/samples.py`, `network/train.py`], [Prepare samples and fine-tune MapMOS],
  [`network/predict.py`], [Predict which points are moving],
  [`pipeline/camera.py`], [Match lidar tracks to image masks],
  [`pipeline/clean.py`], [Combine detections, add low points and save both maps],
  [`annotation/`], [Label test clips in a browser],
  [`evaluate.py`], [Compare predictions with the test labels],
)

#heading(level: 2, numbering: none)[Appendix B. Running the code]

These commands run from `dynamic-removal/` with the data and trained weights in place.

#block(inset: (left: 0.5em))[
  #set text(font: "DejaVu Sans Mono", size: 10pt)
  ```
  ./run_all.sh full60_d008_0923_1344_c002
  third_party/envs/dyn/bin/python evaluate.py
  ```
]

The first command cleans one recording. The second uses the saved predictions and test labels to reproduce @tab-compare and check the change shown in @fig-wheels.

#heading(level: 2, numbering: none)[Appendix C. Settings]

#ttable((auto, 1fr, auto), (left, left, left), ([Step], [Setting], [Value]),
  [1], [Voxel size per scan and maximum range], [10~cm and 40~m],
  [1], [Ground height in each 50~cm cell], [5th percentile, updated every 5~s],
  [2], [Surface normal filter threshold], [0.3],
  [3], [Height range for clustering], [20~cm to 3~m],
  [3], [DBSCAN radius and minimum sample count], [40~cm and 5 points],
  [3], [Maximum matching distance and gap], [80~cm and 5 scans],
  [4], [MapMOS training], [Adam, learning rate $10^(-4)$, batch size 8],
  [4], [Share of moving points to remove a track], [At least 30~%],
  [5], [Minimum Mask R-CNN detection score], [0.7],
  [5], [Views and mean share of points in masks], [At least 2 views and over 50~%],
  [6], [Height of low points above the ground], [10--20~cm],
  [6], [Horizontal distance to a marked point], [Under 30~cm in the same scan],
)
