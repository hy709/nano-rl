# nano-rl

同一条采样循环。GRPO、RLOO、DrGRPO 是同一组奖励上的三个优势函数，旋钮只有一个：采样权重比正在更新的那份落后几步。下图是 seed 0、1、2 的平均。在学习率 `3e-3` 下，落后 0 步的曲线爬得更慢，因为它的概率比恒为 1，一次都不裁剪；落后 1 步大约裁掉一成，终点更高。20 道没训练过的加法仍然接近瞎猜，模型在记采样到的题。

One sampling loop. GRPO, RLOO, and DrGRPO are three advantage functions of the same rewards. The only knob is how many updates the sampler lags the actor.

![Training exact match by method and lag, and step time](runs/sweep.png)

The task is the units digit of `a + b`. The prompt is four tokens, the answer is one digit, the reward is 1 when that digit matches. Eighty prompts are trained, twenty are held out. The curve is greedy exact match on the training prompts. The gray line is the most common training answer (0.125). Each line is the mean of three seeds.

## What this run shows

Defaults: 200 steps, batch 32, group 16, Adam learning rate `3e-3`, clip `0.2`. Mean of the last 10 steps:

| | lag 0 | lag 1 | lag 4 |
|---|---:|---:|---:|
| GRPO | 0.64 | 0.75 | 0.72 |
| RLOO | 0.40 | 0.63 | 0.61 |
| DrGRPO | 0.36 | 0.59 | 0.55 |

GRPO divides by the group standard deviation, so its advantages are larger and it climbs further at the same learning rate. RLOO and DrGRPO only center the reward, and stay close to each other.

Lag 0 never clips: the sampler and the actor are the same weights, so the probability ratio is 1. Lag 1 clips about 10% of the ratios. Lag 4 clips about 35%. On this task the unclipped on-policy step is the slower climb. One step of staleness, with the clip, finishes higher. Four steps finishes between the two.

Held-out exact match on the 20 unseen sums stays low. GRPO is about 0.23 at every lag. RLOO and DrGRPO at lag 0 stay under 0.05. The policy is fitting prompts it samples. It has not become a general adder.

Step time sits around 10 ms and does not follow the lag. There is one process, so a stale copy costs a ratio, not a device.

## The loop

Two copies of one causal transformer.

1. Load the sampler with the actor from `lag` updates ago. Lag 0 loads the current actor. Until `lag` updates exist, the sampler stays on the initialization.
2. Draw a group of answer digits from the sampler.
3. Score exact match.
4. Compute advantages with the selected function.
5. Take one clipped step on the actor. The ratio is `π_actor / π_sampler`.

```
A_i = (r_i - mean) / std            GRPO
A_i = r_i - mean of the others      RLOO
A_i = r_i - mean                    DrGRPO
```

The first figure uses one surrogate for all three: the minimum of `ρ A` and `clip(ρ, 1-ε, 1+ε) A`, then negated.

## Newer surrogates, same advantage

GRPO stays the advantage. CISPO, SAPO, and DAPO's asymmetric clip are the 2026 updates that change the ratio, not the baseline. GSPO is in the code and is not on this figure: with one answer token its sequence ratio is the token ratio, so the curve would copy GRPO clip.

![GRPO advantage with four surrogates](runs/losses.png)

Same budget as the first figure, advantage fixed to GRPO. Mean of the last 10 steps:

| | lag 0 | lag 1 | lag 4 |
|---|---:|---:|---:|
| GRPO clip | 0.64 | 0.75 | 0.72 |
| CISPO | 0.64 | 0.55 | 0.35 |
| SAPO | 0.62 | 0.60 | 0.46 |
| DAPO clip | 0.64 | 0.77 | 0.74 |

Lag 0 makes the ratio 1, so the hard clips agree and only SAPO's gate is different. Once the sampler is stale, CISPO keeps a gradient on ratios the clip would have dropped, and that update hurts. SAPO's soft gate does the same, more mildly. DAPO only widens the upper clip from 0.2 to 0.28; it is a small gain over the symmetric clip, and lag 1 is still the highest point (0.77). This panel is not the rest of DAPO. Dynamic sampling and overlong shaping need a long answer.

## One objective, weight and baseline locked

The clip multiplies a uniform group advantage by a truncated ratio. Those are two different measures. On a fixed group the actor's reweighted reward is one number,

```
ρ = π_actor / π_sampler
Ĵ = (ρ · r) / (ρ · 1)
```

and its derivative in log π is `ω (r − Ĵ)` with `ω = ρ / (ρ · 1)`. The baseline is that same `ω`. Adding a constant to every reward in the group does not change the derivative. The training objective divides by the stopped standard deviation of `r − Ĵ`, then subtracts half the mean squared log-ratio:

```
M = mean(Ĵ / σ) − (1/2) mean((log ρ)^2)
```

`σ` is stopped, so on one group the reward term is a positive multiple of `∇Ĵ`. The penalty's derivative is `log ρ` itself, which is zero at ratio 1. There the whole gradient equals GRPO. The coefficient is not searched: under the same mean as the clipped surrogate, the derivative in each log-ratio is `(log ρ) / N`.

The symmetric clip is not this gradient. Two groups make that concrete. With `r = (0, 0.25, 1)` and `ρ = (1, 8, 0.1)`, a clip step lowers `Ĵ`. With `r = (0.5666, 0.2269, 0.6664)` and log `ρ = (0.0988, −1.5723, 0.4734)`, a clip step has negative inner product with `∇M`.

![GRPO clip against the self-normalized objective](runs/snis.png)

Same budget, GRPO clip against this objective. Mean of the last 10 steps, three seeds:

| | lag 0 | lag 1 | lag 4 |
|---|---:|---:|---:|
| GRPO clip | 0.637 | 0.754 | 0.717 |
| SNIS | 0.595 | 0.816 | 0.889 |

Lag 0 is the shared gradient, and the two curves stay together until finite differences split them. Once the sampler is stale, clip steps are not always ascents of `M`: 10 of 600 steps at lag 1, and 20 of 600 at lag 4. The SNIS step is an ascent on every step. Training exact match rises with the lag instead of peaking at lag 1. Held-out exact match at lag 4 is 0.400 for SNIS and 0.228 for the clip. The policy is still fitting prompts it samples.

## Leave-one-out under a stale sampler

The group reward of the actor on one prompt is `J(π) = E_π[r]`. The sampler draws `G ≥ 2` i.i.d. answers from `μ` and only those rewards are observed, with `ρ_i = π(a_i) / μ(a_i)`. A stale sampler is one more `μ`. The identities hold at every lag and every finite `G ≥ 2`.

Self-normalized importance sampling on that group is biased at finite `G`:

```
Ĵ = (ρ · r) / (ρ · 1)
```

Binary reward, `π(correct) = 1/2`, `μ(correct) = 1/5`, `G = 2`. Then `J(π) = 1/2`. Enumerating the four pairs gives `E[Ĵ] = 37/125`.

The leave-one-out importance-weighted estimator is unbiased for the same `J`. With `ρ̄_{−i}` the mean of the other ratios,

```
c_i = (1 + ρ_i − ρ̄_{−i}) / G
T   = Σ_i c_i r_i
```

The coefficients sum to 1, so a constant shift of every reward shifts `T` by that constant. Differentiating in `u_k = log π(a_k)` gives off-policy RLOO:

```
∂T/∂u_k = ρ_k (r_k − b_{−k}) / G
```

`b_{−k}` is the mean of the other rewards, so the same shift leaves the score unchanged. At `ρ = 1` the gradient equals `−mean(ρ A)` for this repo's RLOO advantage `A_i = r_i − mean of the others`, exactly. That advantage is `G/(G−1)` times the centered reward, and the equality uses it as written. This is Kool et al. RLOO with an importance weight, not a new algorithm.

The group self-normalized reward `Ĵ` already in `nano_rl/loss.py` is the nearest estimator that fails unbiasedness: on this binary instance its expectation is `37/125`.

![GRPO clip, SNIS, and off-policy RLOO](runs/rloo.png)

Same budget as the figure above. The third panel is that leave-one-out loss. Mean of the last 10 training steps, three seeds:

| | lag 0 | lag 1 | lag 4 |
|---|---:|---:|---:|
| GRPO clip | 0.637 | 0.754 | 0.717 |
| SNIS | 0.595 | 0.816 | 0.889 |
| off-policy RLOO | 0.384 | 0.410 | 0.219 |

Held-out exact match on the 20 unseen sums:

| | lag 0 | lag 1 | lag 4 |
|---|---:|---:|---:|
| GRPO clip | 0.230 | 0.258 | 0.228 |
| SNIS | 0.183 | 0.327 | 0.400 |
| off-policy RLOO | 0.043 | 0.050 | 0.037 |

Each step logs the mean absolute gap between `Ĵ` and `T` on that step's groups. Both estimate `J(π)`. At lag 0 the ratio is 1, both reduce to the group mean, and the gap is 0. Mean `|Ĵ − T|` over steps and seeds:

| | lag 0 | lag 1 | lag 4 |
|---|---:|---:|---:|
| GRPO clip | 0 | 0.0018 | 0.0153 |
| SNIS | 0 | 0.0011 | 0.0069 |
| off-policy RLOO | 0 | 0.0013 | 0.0088 |

At lag 0 the ratio is 1, so off-policy RLOO is this repo's RLOO advantage and the clip would have been inactive. Training exact match is 0.384. With a stale sampler it is 0.410 at lag 1 and 0.219 at lag 4. Held-out stays under 0.05. The absolute gap between `Ĵ` and `T` grows with the lag and, at `G = 16`, stays under 0.02. On this toy the unbiased update sits below the clip and below SNIS at every lag. The policy is still fitting prompts it samples. It has not become a general adder.

## Run

```
pip install -r requirements.txt
python -m nano_rl
```

That writes `runs/sweep.json` and `runs/sweep.png`. The second figure is:

```
python -m nano_rl --methods grpo --losses clip cispo sapo dapo --out runs/losses.json
```

The self-normalized objective is:

```
python -m nano_rl --methods grpo --losses clip snis --out runs/snis.json
```

Off-policy RLOO is the third loss on the same budget:

```
python -m nano_rl --methods grpo --losses clip snis rloo --out runs/rloo.json
```
