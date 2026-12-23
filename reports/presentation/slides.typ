#set document(title: "Removing People and Vehicles from Lidar Maps of Robot Dogs", author: "Nikita Pichugin")
#set page(paper: "presentation-16-9", margin: (x: 46pt, top: 36pt, bottom: 38pt),
  footer: context {
    if counter(page).get().first() > 1 {
      align(right, text(size: 10pt, fill: luma(95), counter(page).display()))
    }
  })
#set text(font: "Roboto", size: 17pt, fill: rgb("#1c232a"), lang: "en", hyphenate: false)
#set par(leading: 0.53em, spacing: 1.05em)
#show strong: set text(weight: "medium")

#let slide(title, body) = {
  pagebreak(weak: true)
  text(size: 27pt, weight: "medium", title)
  v(1fr)
  body
  v(1fr)
}
#let photo(name) = image("../figures/" + name + ".jpg", width: 100%)
#let caption(body) = text(size: 14pt, body)
#let pair(left, right, a, b) = grid(
  columns: (1fr, 1fr), column-gutter: 16pt, row-gutter: 10pt,
  photo(left), photo(right), caption(a), caption(b),
)
#let key(colour, label) = [#box(width: 10pt, height: 10pt, radius: 5pt, fill: colour) #label]
#let removed = key(rgb("#2a78d6"), [Removed])
#let left-in-map = key(rgb("#eb6834"), [Left in the map])
#let background = key(rgb("#1baf7a"), [Background removed by mistake])

#text(size: 15pt)[HSE University #h(1fr) Project internship at the Robotics Lab, Sber]
#v(1fr)
#text(size: 33pt, weight: "medium")[Removing People and Vehicles \
  from Lidar Maps of Robot Dogs]
#v(1fr)
#photo("map_street")
#v(1fr)
*Nikita Pichugin*, group ИИКЗ-2 #h(1fr) December 2026 \
#text(size: 15pt)[Gleb Neshchetkin, project tutor]

#slide[What should stay in a street map?][
  Our robot dogs use 3D maps to find their way around. When I merged the lidar scans,
  people crossing the road left trails of points. You can see them across the middle of the left map.
  #v(1fr)
  #photo("before_after")
  #v(1fr)
  A parked car can stay in the same spot for the whole recording and be gone by the next walk.
  I wanted to remove people and vehicles even when they stood still.
]

#let flow = block(width: 100%, height: 166pt, {
  set text(size: 14pt)
  let node(x, y, label, net: false) = place(dx: x, dy: y,
    box(width: 108pt, height: 44pt, radius: 3pt,
      stroke: if net { 1.3pt + rgb("#2a78d6") } else { 0.7pt + luma(140) },
      align(center + horizon, label)))
  let line-to(a, b) = place(line(start: a, end: b, stroke: 1pt + luma(80)))
  let arrow(x, y, angle: 0deg) = place(dx: x - 7pt, dy: y - 4pt,
    rotate(angle, origin: right + horizon, polygon(fill: luma(80), (0pt, 0pt), (7pt, 4pt), (0pt, 8pt))))
  let across(x, y) = {
    line-to((x, y), (x + 20pt, y))
    arrow(x + 20pt, y)
  }
  node(0pt, 0pt, [1 Align scans])
  node(128pt, 0pt, [2 Find motion])
  node(256pt, 0pt, [3 Track objects])
  node(384pt, 0pt, [4 MapMOS], net: true)
  node(128pt, 122pt, [Photos])
  node(256pt, 122pt, [5 Mask R-CNN], net: true)
  node(512pt, 61pt, [6 Low points])
  node(640pt, 61pt, [7 Save maps])
  for x in (108pt, 236pt, 364pt) { across(x, 22pt) }
  across(236pt, 144pt)
  across(620pt, 83pt)
  line-to((310pt, 44pt), (310pt, 122pt))
  arrow(310pt, 122pt, angle: 90deg)
  line-to((492pt, 22pt), (566pt, 22pt))
  line-to((566pt, 22pt), (566pt, 61pt))
  arrow(566pt, 61pt, angle: 90deg)
  line-to((364pt, 144pt), (566pt, 144pt))
  line-to((566pt, 144pt), (566pt, 105pt))
  arrow(566pt, 105pt, angle: -90deg)
})

#slide[How I cleaned each recording][
  Each Deep Robotics M20 Pro has two lidars and four fisheye cameras. I used ten scans per
  second from each lidar and five frames per second from each camera.
  #v(1fr)
  #flow
  #v(1fr)
  I wrote the tracker and combined the results from two networks.
  *MapMOS* finds motion in lidar scans. *Mask R-CNN* recognises people and vehicles in photos.
]

#slide[How I labelled motion for training][
  #grid(columns: (1fr, 1.23fr), gutter: 30pt, align: horizon,
    [
      I used DBSCAN to group lidar points and tracked each group across scans.
      I labelled each track using the distance it travelled and votes from DUFOMap and a surface normal filter.

      Once, the tracker switched from a folded umbrella to a moving object. It marked the umbrella as moving too.

      I started checking tracks one second at a time and left uncertain parts out of training.
    ],
    [
      #photo("walker")
      #v(9pt)
      #caption[#removed #h(13pt) #left-in-map]
      #v(7pt)
      #caption[#background]
    ])
]

#slide[Can the camera spot a person standing still?][
  I projected lidar tracks onto the photos and checked those visible in at least two views.
  I removed a track if, on average, over half its points fell inside the Mask~R-CNN outlines.
  #v(1fr)
  #pair("standing", "standing_dusk",
    [*Daylight.* The camera detected the person. My program removed the blue points.],
    [*Dusk.* The camera missed this person. They stood still, so the orange points stayed in the map.])
]

#slide[The row of points under a parked car][
  I ignored the lowest 20~cm when grouping points to keep the road separate.
  That left a row of points under parked cars. I extended my rule for wheels to cars detected by the cameras.
  #v(1fr)
  #pair("feet_cars_before", "feet_cars_after",
    [*Before.* The orange points stayed in the map.],
    [*After.* Most of the orange row is gone.])
  #v(1fr)
  #caption[I also removed points 10–20~cm above the road if they were within 30~cm horizontally of a higher point marked for removal in the same scan. Overall IoU rose from *71.7% to 75.9%*.]
]

#slide[Lidar and camera results on 35 hand-labelled scans][
  I had 24 one-minute recordings from four robots. I used 15 for training, two for validation
  and seven for testing. From each test recording I took a ten-second clip and labelled five scans.
  #v(1fr)
  #line(length: 100%, stroke: 0.5pt)
  #v(0.7em)
  #grid(columns: (1fr, 1fr, 1fr), align: center, row-gutter: 12pt,
    ..("75.9%", "91.6%", "81.6%").map(n => text(size: 38pt, weight: "medium", n)),
    [Point IoU], [Recall], [Precision])
  #v(0.7em)
  #line(length: 100%, stroke: 0.5pt)
  #v(1fr)
  Of the *20,702 points* I labelled on people and vehicles, about two thirds belonged to objects that
  stayed still. My program removed *0.6% of the background points* by mistake.
]

#slide[Which method worked best?][
  #set text(size: 15pt)
  #let rule = table.hline(stroke: 0.6pt)
  #table(columns: (1fr, auto, auto), align: (left, right, right),
    stroke: none, inset: (x: 9pt, y: 7pt),
    rule,
    table.header([*Method*], [*Moving only, IoU (%)*], [*All people and vehicles, IoU (%)*]),
    rule,
    [DUFOMap], [23.2], [16.3],
    [Surface normal filter], [35.1], [18.6],
    [MapMOS with original weights], [43.5], [18.6],
    [MapMOS after fine-tuning], [58.2], [23.1],
    [DUFOMap and normal filter with tracking], [54.3], [19.8],
    [Lidar only, with tracking and MapMOS], [*62.0*], [25.6],
    [Camera masks applied to tracks], [28.4], [62.3],
    [Lidar and cameras together], [55.3], [*75.9*],
    rule)
  #v(1fr)
  #text(size: 17pt)[Lidar alone scored highest on moving objects. Across all people and vehicles, it removed
  only 28.9% of the labelled points. Adding cameras raised that to 91.6%.]
]

#slide[How much did MapMOS help?][
  I fine-tuned MapMOS for 15 epochs on 2,386 samples labelled by my tracker.
  If MapMOS marked at least 30% of the points in a track as moving, I removed the whole track.
  #v(1fr)
  #grid(columns: (1fr, 1fr), column-gutter: 42pt, row-gutter: 15pt,
    [*Fine-tuning MapMOS*], [*Replacing MapMOS with tracker labels*],
    text(size: 29pt)[43.5% → 58.2% IoU], text(size: 29pt)[75.9% → 75.7% IoU],
    [On moving objects, MapMOS alone gained 14.7 percentage points. It also stopped marking parts of a metal fence as moving.],
    [I kept the camera step and tested on all people and vehicles. Using my tracker’s labels instead of MapMOS cost only 0.2 percentage points.])
]

#slide[What I saved after each walk][
  #grid(columns: (1.7fr, 1fr), gutter: 28pt, align: horizon,
    [
      #photo("map_parking")
      #v(10pt)
      #caption[The long trails across the parking area disappeared. Parts of the parked cars on the right stayed in the map.]
    ],
    [
      For each of the 24 recordings I saved two files.

      *`map_clean.ply`* contains the cleaned map.

      *`map_removed.ply`* contains the points I took out.

      I open both in CloudCompare to check what I lost.
    ])
  #v(1fr)
  Processing one minute of data took about four minutes on my laptop with an RTX~4080.
]

#slide[Why I kept the cameras][
  I originally planned to use photos only for training labels. After seeing how many parked cars
  and stationary pedestrians the lidar missed, I used the cameras on every recording.
  #v(1fr)
  #grid(columns: (1.45fr, 1fr), gutter: 28pt, align: horizon,
    [
      #photo("fence_walker")
      #v(9pt)
      #caption[#removed #h(13pt) #left-in-map]
    ],
    [
      *One case I still need to solve*

      My tracker grouped the person on the right with the wall. Most points belonged to the wall, so part of the person stayed in the map.

      I’d use the person’s outline in the photo to split the group before deciding which points to remove.
    ])
]
