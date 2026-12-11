# 🧬 Neuroevolution Game Training Platform

Pure evolution (GA + neural nets). **No backprop, no gradients.**
Python engine (numpy only) + any HTML/CSS/JS game running in a browser / WebView / headless Chromium.

## Run
```bash
pip install numpy
python run.py --game flappy --pop 200 --hidden 16,16
# open http://127.0.0.1:8000  ->  press "Start training"
```
Other games: `--game cartpole`. Options: `python run.py -h`
(`--pop`, `--episodes`, `--elite`, `--mut-rate`, `--mut-sigma`, `--gens`, `--resume` ...)

- **Watch best** button replays the best genome with `render()`.
- Best genome auto-saved: `runs/<game>/best.json`; population checkpoint: `pop.npy` + `meta.json` (`--resume`).
- **Android/Termux:** run `python run.py` in Termux, open Chrome at `http://127.0.0.1:8000`. (Or load that URL in your app's WebView.)
- **More speed (parallel):** open the URL in several tabs, or `python scripts/headless_workers.py --workers 4` (needs playwright).

## Architecture
```
 Engine (Python)                          Worker page (browser/WebView)
 population, selection, crossover,  <-->  web/app.js: runs the MLP + full episodes inside the page
 mutation, elitism, checkpoints   HTTP    through window.GameAPI, returns fitness
```
Episodes run inside the page (no per-step network round-trip) => fast. Observation -> NN -> action -> `step()` happens each tick.
All games in one generation use the same seeds => fair fitness comparison.

### HTTP/JSON protocol (port the engine to Rust / C++ by implementing just this)
| call | purpose |
|---|---|
| `POST /api/register {obs_size, action}` | worker reports game dimensions, engine builds the network |
| `GET /api/job` | `{gen, seeds, max_steps, sizes, action, jobs:[{id, genome}]}` or `{wait:true}` |
| `POST /api/result {gen, results:[{id, fitness}]}` | fitness back; when all in, next generation |
| `GET /api/state`, `/api/best`, `/api/info` | dashboard data |

Genome layout (flat float array): per layer `W[in*out]` row-major (`i*out+j`) then `b[out]`; tanh hidden, linear output.
Discrete action = argmax of outputs; continuous = tanh of outputs.

## Add your own game: `games/<name>/index.html`
```js
window.GameAPI = {
  seed(n){},                 // optional but recommended (seeded RNG, e.g. mulberry32)
  reset(){},
  step(action){ return {observation, reward, done, info} },  // ONE fixed tick, no requestAnimationFrame
  getObservation(){},        // normalized numbers, fixed length
  getFitness(){},            // cumulative score at episode end
  isDone(){},
  render(){},                // optional, only called when watching
  getActionSpace(){ return {type:'discrete', n:2} }  // or {type:'continuous', shape:[2]}
}
```
Then `python run.py --game <name>`. Fitness is whatever `getFitness()` returns, so any game defines its own objective.

## Notes
- Best-ever is chosen from per-generation winners evaluated on that generation's seeds (noisy); `--episodes` higher = more reliable.
- Mutation strength self-adapts (shrinks on progress, grows on stagnation).
