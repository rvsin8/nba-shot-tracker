# Shot Clock

Use the two-lane event tape to inspect **when** the tracker fires, separately from whether its made/missed labels are correct. The starting example is invented and contains no video. Enter your own reference and detection timestamps in whole milliseconds relative to the same clip origin. Adjust the matching window to see which differences disappear and which are still unpaired.

From the repository root:

```sh
python -m http.server 8000
# Open http://localhost:8000/shot-clock/ in your browser.
node --test shot-clock/*.test.mjs
```

This JavaScript viewer has no dependencies or requests beyond its four static source files. The form does not send or persist inputs. It is separate from the Python pipeline, which exports a trajectory, not this timestamp annotation format. No automated tracker integration, new benchmark, or game footage is included.

**Assignment rule.** Sort both lanes. Assign each event at most once, with pairs permitted at absolute error ≤ the selected window. Maximize the number of pairs, then minimize total absolute error among those solutions. The order-constrained dynamic program has O(mn) time and space and deterministic tie-breaking. Repeated timestamps stay separate. The tests compare 15,680 small cases against unrestricted brute force and exercise real UI event handlers with a Node DOM stub; they do not certify browser rendering. The call sheet reports the same pairing as the graphic without relying on color.
