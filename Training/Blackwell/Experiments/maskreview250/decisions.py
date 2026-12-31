"""Per-photo visual decisions for the December 29 GoBreed training annotation review."""
# Numbers 201-250 refer to the pilot. Numbers 21-29 are detector candidates.
# Keep every candidate decision auditable, including exclusions and reconciliations.
accept={
 7:[21,22],14:[21,22],19:[21],22:[21,22],23:[21],24:[21,22],29:[21],32:[21],33:[21],
 34:[21,22,23],35:[21],37:[21],39:[21],40:[21],46:[21],49:[21],54:[21],60:[21],62:[21],
 64:[21],67:[21],77:[21,22],109:[21],110:[21],112:[21,22,23],119:[21,22,23,24],
 121:[21],122:[21],123:[21],124:[21],125:[21],130:[21],131:[21],140:[21],141:[21],
 168:[21,22],169:[21,22],177:[22],189:[21],190:[21],194:[21],198:[22],199:[21]}
combine={(20,21):2,(30,21):4,(75,21):5,(177,21):3}
omit={
 (17,21):'Obscured detail under the rails. No clear separate animal outline.',
 (18,21):'Narrow fabric or clothing at the edge.',
 (23,22):'Border sliver or tail. Cannot establish a separate animal.',
 (26,21):'Unresolved cut-off fragment next to the existing animal at the left border.',
 (28,21):'Insufficient evidence between the rails for another animal.',
 (28,22):'Indeterminate corner fragment.',
 (28,23):'Indeterminate corner fragment.',
 (40,22):'Only a narrow tail-like shape against the blown-out edge.',
 (53,21):'Dark fragment beside the enclosure hardware.',
 (63,21):'Rail and background fragments. No identifiable individual.',
 (66,21):'Concrete edge in the foreground.',
 (68,21):'Sliver at the frame edge. No identifiable individual.',
 (83,21):'Branch and obscured corner detail. No reliable animal boundary.',
 (97,21):'Distant unresolved spot measuring about 13 by 12 pixels.',
 (111,21):'Shadowed gap in the building behind the handler.',
 (185,21):'Thin fragment at the edge of the animal already labeled.',
 (198,21):'Concrete feeding trough in front of the cow.'}
# Other proposals for the pilot survived visual screening.
extra={43:[31],44:[31],161:[31],162:[31],163:[31],197:[31],201:[31],202:[31],
       203:[31,32],206:[32],209:[32,33],220:[31,32],226:[31,32]}
pilot_notes={
 1:'Market scene. Separate foreground edge animals and distant cattle between people. The far row is crowded.',
 2:'Spotted cow with other cattle behind it. Dark animals overlap a text overlay and a post.',
 3:'Market herd behind main animal. Several legs and heads cut off by the top border.',
 4:'Separate standing and resting cattle through rails. The hidden brown head below the rail belongs with its body.',
 5:'Three more cattle behind the foreground animal.',
 6:'Separate near and distant cattle. Some small silhouettes near the vehicles are indistinct.',
 7:'Four legs of one cropped animal enter at the top edge.',
 8:'Separate spotted animal and two background cattle through the fence.',
 9:'Cattle in the market and on the right edge. The two farthest animals are very small.',
 11:'Separate calf under the adult and animal to the left. Existing primary boundary kept at the legs.',
 13:'Spotted animal visible above the foreground back.',
 16:'Dark animal behind the calf at the feeding wall.',
 20:'A row of cattle overlaps at the trough. Heads and legs behind the near animal are only partly visible.',
 22:'Separate animals on either side of the handler.',
 26:'Resting animal at left, dark animal on the right and a small background animal. Remaining distant row cannot be separated reliably.',
 33:'Outside the flagged set. Dark head and neck behind the white animal near the tree.',
 34:'Two calves overlap under the adult. Foreground calf takes precedence at the contact.',
 39:'Another animal is partly visible behind the white cow.',
 45:'Second animal near the gate.',
 50:'Second animal behind the primary animal at the right edge.'}
focus={
 14:'Separate the lowered head and two overlapping backs.',
 20:'Associate the partial tail with the animal on the right.',
 23:'Keep the animal behind the rail separate from the blue clothing.',
 29:'Avoid assigning the rear horn to the cropped animal on the left.',
 30:'Join the visible head and rump of the same brown animal.',
 34:'Separate overlapping standing animals behind the near pair.',
 43:'Split the visible legs of a lighter animal from the brown animal.',
 44:'Separate the pale hindquarters and legs from the nearer brown animal.',
 75:'Attach the head above the rump to its existing body.',
 83:'Keep the red halter separate from visible fur.',
 140:'Remove a fence post from the strip above the wall.',
 158:'Remove the adult ear from the calf region.',
 177:'Assign the leftmost head to its existing body.',
 189:'Return the ear to the foreground cow and remove overlap.',
 190:'Connect visible portions of the animal behind the trough and the adult.',
 197:'Recover the dark dewlap edge and the animal partly visible above the rear cow.',
 198:'Exclude the concrete divider and trough. Redraw the small muzzle, recover the dewlap and separate the far animal.',
 199:'Keep rear animal separate from adult and calf.'}
for i in (161,162,163):focus[i]='Extract the nursing calf from the adult, using the visible belly, legs and tail.'
for i in (121,122,123,124,125,141):focus[i]='Partly visible animal beyond the wall, compared across adjacent frames.'
