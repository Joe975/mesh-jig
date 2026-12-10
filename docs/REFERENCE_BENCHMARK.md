# Six-view reference sheet benchmark

The numeric contract counts six checks. Front/back, left/right and top/underside must each reach
95% silhouette overlap after mirroring, with no foreground touching a crop edge. Width, depth and
height must each stay within 5% spread at the image's original scale. A visual review checks camera
angles, features and pose separately.

## One source image across four generators

The four dolphin workflows started from the same image. The earlier retries used different feedback
by provider. The three additional attempts used a silhouette guide derived from each workflow's
best available sheet along with the original source image. The values count passed checks out of six.

| Image generator | Earlier attempts | Three additional attempts |
| --- | --- | --- |
| Codex ImageGen | 2 | 5, 6, 6 |
| Antigravity | 3 | 6, 6, 6 |
| GPT Image 2 API | 0, 0, 6 | 1, 2, 2 |
| Local Qwen Image 2.1 | 1, crop failure, 1, 1 | 0, 0, 0 |

Antigravity's three passing sheets show the face, rear flukes and pale underside. One Codex sheet
passed the numeric contract without clearly defined rear flukes. The OpenAI API's earlier dolphin
pass did not repeat in the additional attempts. The three local Qwen outputs use distinct seeds.

## Six additional subjects through the GPT Image 2 API

Three cases supplied one image each. The other three supplied text descriptions. The standalone
runner used up to three attempts, then a separate trial added three more per subject. All six cases
produced automatic crops. None passed every check. The rescue robot was the only one to improve its
best score during the extra rounds.

| Subject | Input | First three attempts | Three additional attempts |
| --- | --- | --- | --- |
| Knitted penguin | Image | 2, 4, 2 | 2, 3, 3 |
| Rescue tripod | Image | 1, 1, 1 | 1, 2, 1 |
| Canvas scout airship | Image | 1, 2, 1 | 1, 0, 2 |
| Ceramic teapot | Text | 3, 3, 2 | 3, 3, 3 |
| Reed dancer | Text | 1, 1, 1 | 1, 1, 1 |
| Origami beetle | Text | 0, 0, 1 | 0, 1, 1 |

All 18 additional sheets missed both the top/underside overlap and depth spread requirements.
The best top/underside overlap was 85.5%, and the smallest depth spread was 13.2%.
