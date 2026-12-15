# DynaBench

DynaBench is an event-camera simulation platform for evaluating vision-language-action grasping, built on RoboTwin. It keeps the SAPIEN scene, a right-arm UR3e with a WSG gripper, the household objects, and the language-conditioned grasp-and-place. The platform adds two event cameras, at the head and the right wrist, simulated inside the physics loop and logged with the RGB frames, so an RGB policy and an event policy are trained and scored on the same episodes.

A pixel fires when log luminance crosses a fixed threshold, rather than by differencing saved RGB frames. The task is a conveyor grasp: one RGB frame can match two belt speeds, while the events in a short window cannot. Four splits share the arm, the objects, and the tray success, and change only this motion. DynaDVS-0 is the event policy we evaluate on this platform.

## Setup

At time \(t\) the benchmark exposes an instruction \(g\) and an observation

$$
o_t=\big(I^{\mathrm{head}}_t,\ I^{\mathrm{wrist}}_t,\ E^{\mathrm{head}}_t,\ E^{\mathrm{wrist}}_t,\ x_t\big).
$$

\(I^{\mathrm{head}}_t\) and \(I^{\mathrm{wrist}}_t\) are RGB frames from the head camera and the right wrist. \(E^{\mathrm{head}}_t\) and \(E^{\mathrm{wrist}}_t\) are the corresponding event streams, each a list of \((x,y,t,p)\). \(x_t\in\mathbb{R}^7\) is the right-arm proprioception, six joint positions and the gripper. The action is an absolute command in the same seven-dimensional space. A policy may emit one step or a chunk of horizon \(H\),

$$
a_{t:t+H-1}=\pi(o_t,g).
$$

An episode succeeds when the named object is in the named tray. Frame annotations provide the target center \(q_t\) and its later positions, so the displacements below can be computed from the release without a separate labeling pass.

## Event simulation

The event streams are not differences of the saved RGB frames. Inside the physics loop, at \(\Delta t_{\mathrm{phys}}=1/250\,\mathrm{s}\), each event camera renders its own color image and converts it to linear luminance,

$$
L=0.2126\,R+0.7152\,G+0.0722\,B.
\tag{11}
$$

A pixel stores the log luminance, with \(\varepsilon=10^{-3}\),

$$
\ell=\log\big(\max(L,0)+\varepsilon\big),
$$

and a reference value \(\ell^\star\). At a sample time \(t\),

$$
\delta=\ell(t)-\ell^\star.
$$

The head camera and the right wrist use the same thresholds, \(C_+=C_-=0.2\). A pixel emits events only when the log change crosses a threshold, and at most \(N_{\max}=10\) events per sample:

$$
\begin{aligned}
n_+&=\min\Big(N_{\max},\ \big\lfloor \delta/C_+\big\rfloor\Big) && \text{if }\delta\ge C_+,\\
n_-&=\min\Big(N_{\max},\ \big\lfloor -\delta/C_-\big\rfloor\Big) && \text{if }\delta\le -C_-,
\end{aligned}
\tag{12}
$$

and \(n_+=n_-=0\) otherwise. The reference then advances by the thresholds that were crossed, so the residual change is kept,

$$
\ell^\star\leftarrow \ell^\star+n_+C_+-n_-C_-.
\tag{13}
$$

The refractory period is zero, and both cameras are sampled on every physics step. For a pixel that fires \(n=n_++n_-\) times, the events are \((x,y,t_k,p)\), with polarity \(p=+1\) when \(n_+>0\) and \(p=-1\) when \(n_->0\). Their timestamps divide the physics step evenly,

$$
t_k=t-\Delta t_{\mathrm{phys}}+\frac{k}{n}\,\Delta t_{\mathrm{phys}},\qquad k=1,\ldots,n.
$$

A positive event is an increase of log luminance and a negative event is a decrease. A faster object crosses \(C_+\) or \(C_-\) more often, so the number of events in a fixed window grows with speed. That is the sensing fact behind \(\kappa\) in (3): the saved RGB frame can share one appearance across many speeds, while the event count in the same interval does not.

## Motion statistic

The chunk succeeds only if it is aimed at where the target will be. That future is fixed by which body is selected and how the selected body moves. The motion statistic is the smallest pair that determines the future positions \(p_{t:t+H}\),

$$
\sigma=(\iota,\kappa),\qquad p^{(\iota)}_{t+h}=\Phi_\kappa\!\left(p^{(\iota)}_t,h\right),\quad h=1,\ldots,H.
$$

\(\iota\) is the selected body and \(\kappa\) is its parameter on a known path family \(\Phi\). The statistic of a task is the minimal sufficient pair:

$$
\mathrm{MS}(\mathrm{task})=\min\big\{\sigma:\ \exists\,\pi^\star\ \text{s.t.}\ \pi^\star(a_{t:t+H-1}\mid o_t,g,\sigma)\ \text{is optimal}\big\}.
\tag{1}
$$

Two path families occur. Each one is numbered in the text so the table can point back to it.

**(2) Fixed straight belt.** The direction \(\mathbf{d}\) and the speed \(v_0\) are the same in every episode, so \(\kappa\) is empty and the current position fixes the future:

$$
\Phi_{v_0}(p,h)=p+v_0\,h\,\Delta t\,\mathbf{d}.
$$

**(3) Straight belt, speed drawn once per episode.** The direction stays \(\mathbf{d}\), and the episode speed \(v\) is constant after it is drawn. Then \(\kappa=v\):

$$
\Phi_{v}(p,h)=p+v\,h\,\Delta t\,\mathbf{d}.
$$

Under (2) the current position is enough. Under (3) a single RGB frame does not identify the speed,

$$
o^{\mathrm{rgb}}(p,v)=o^{\mathrm{rgb}}(p,v')\quad\text{for}\quad v\neq v',
$$

and the optimal chunks for \(v\) and \(v'\) differ. The lead is \(v\) times the time still to run, along the fixed belt direction \(\mathbf{d}\).

Let \(\mathcal{B}_t\) be the bodies on the belts. Selection reads the instruction and the current image,

$$
\iota=S(g,o^{\mathrm{rgb}}_t)\in\mathcal{B}_t.
$$

The binding is trivial when \(|\mathcal{B}_t|=1\). Otherwise \(S\) returns the named appearance and, when two belts are present, the named side \(\beta(\iota)\in\{L,R\}\). Every candidate is visible, so \(\iota\) adds no entry to \(\kappa\).

Four annotated displacements are the coordinate form of \(\kappa\),

$$
\Delta_h=p_{t+h}-p_t,\qquad h\in\{4,8,12,16\}.
$$

On (3) they lie on the belt and scale with the horizon:

$$
\det[\Delta_{h_1},\Delta_{h_2}]=0, \qquad \|\Delta_h\|\propto h.
\tag{5}
$$

## Tasks

The four tasks are built from one grasp-and-place goal by changing the belt layout, the speed, and how the instruction names the target. Table 1 lists the resulting statistic.

| Task | What is placed on the belt | Motion formula | \(\sigma\) |
|---|---|---|---|
| block | one object, straight belt, speed fixed at \(v_0\) | (2) | \(p_t\) |
| rand_speed | one object, straight belt, a new speed \(v\) each episode | (3) | \((p_t,v)\) |
| multi | \(2\)–\(4\) objects on one straight belt, \(v\in[0.10,0.30]\,\mathrm{m/s}\) | (3) | \((p^{(\iota)}_t,v)\) |
| dual | \(2\)–\(4\) objects on a left or a right belt, \(v\in[0.10,0.30]\,\mathrm{m/s}\) | (3) | \((p^{(\iota)}_t,v)\) |

**block.** One household object rides a straight belt at a single speed \(v_0\) shared by every episode. The instruction names that object and the destination tray, for example “grasp the bell and put it in the blue tray.” Its future position is equation (2), so the grasp is fixed by where the object is now.

**rand_speed.** The scene is unchanged: one object, one straight belt, one tray. The belt speed is drawn separately for each episode from \([0.10,0.30]\,\mathrm{m/s}\) and then held constant, so the future position is equation (3). Two episodes can show the object at the same image location and still require different leads.

**multi.** Each episode places two, three, or four objects in a row on one straight belt, three on average, with speed drawn from \([0.10,0.30]\,\mathrm{m/s}\). The instruction names one of them, for example “pick up the apple.” The chosen object still moves by equation (3). The added demand is \(\iota=S(g,o^{\mathrm{rgb}}_t)\): the other objects are visible distractors on the same belt.

**dual.** Two straight belts run side by side, one on the left and one on the right. An episode places two to four objects and draws the speed from \([0.10,0.30]\,\mathrm{m/s}\). The instruction names both the object and the belt, for example “grasp the mouse on the left conveyor.” The chosen object still moves by equation (3). Selection now returns the appearance together with the side, \(\beta(\iota)\in\{L,R\}\).

## What the recordings show

Figure 3 checks that the simulated event camera records belt speed. It uses the `_2` recordings, 100 episodes each, on the three splits where \(v\) is drawn from \([0.10,0.30]\,\mathrm{m/s}\). `block` is omitted: every episode uses \(v_0=0.10\,\mathrm{m/s}\). Each point is one episode, in head-camera events per saved frame. Panels have separate vertical scales. The line is the least-squares fit and the open circles are bin medians.

![Head-camera events per saved frame against logged belt speed for rand_speed, multi, and dual.](figures/dynabench_speed_events.svg)

**Figure 3.** Head-camera events per saved frame against belt speed. The rate rises with speed on `rand_speed` (\(r=0.54\)) and `multi` (\(r=0.53\)). On `rand_speed` the bin median moves from about 4.1k events per frame in \([0.10,0.15]\,\mathrm{m/s}\) to about 5.3k in \([0.25,0.30]\). `multi` lies above `rand_speed` in every bin because the extra objects add events, while the correlation is almost unchanged. `dual` is a lower, flatter cloud (\(r=0.38\), about 0.6k to 2.0k): objects split across two belts present less moving edge to the head camera.

Speed and the event count move together: a faster edge crosses the thresholds in (12) in more pixels. The count alone still does not identify \(v\). The cloud is wide. In the slowest `rand_speed` bin the rate already runs from about 3.2k to 6.3k events per frame, and `block`, at one fixed speed, runs from about 2.7k to 7.8k. Object size, texture, and the other bodies on `multi` and `dual` shift the count by as much as the speed sweep from \(0.10\) to \(0.30\,\mathrm{m/s}\). Two episodes can share a rate and still require different leads. RGB separates those cases. It shows which object the instruction names and how large or textured that object is, while the event window carries the speed that one RGB frame does not contain. DynaDVS-0 fuses the two rather than reading \(\kappa\) from the event count.

![Object counts on multi and dual, and median event rate and episode length on all four splits.](figures/dynabench_composition.svg)

**Figure 4.** Left: episodes with 2, 3, or 4 objects, 100 episodes each. `multi` is 29 / 33 / 38, and `dual` is 31 / 37 / 32 with 50 on each belt. Right: median head-camera events per frame, and median episode length. `dual` runs about 293 frames and records about 1.3k events per frame, against about 134 frames on `rand_speed`.

## Protocol

Policies are trained on the released demonstrations and scored by success on held-out episodes of the same split. The observation above supports an RGB policy \(\pi_R\), which drops both event streams, and an event policy \(\pi_E\), which keeps them. Motion sufficiency predicts when the two agree. Writing the extra arguments as oracles logged with the episode,

$$
\begin{aligned}
\pi_R(o^{\mathrm{rgb}},g)&\approx\pi_E && \text{on block}, \tag{7}\\
\pi_R(o^{\mathrm{rgb}},g,v)&\approx\pi_E && \text{on equation (3)}, \tag{8}\\
\pi_R(o^{\mathrm{rgb}},g,q_t,v)&\approx\pi_E && \text{on multi and dual}. \tag{9}
\end{aligned}
$$

Equation (7) is the fixed-speed control. Equation (8) attributes a `rand_speed` gap to \(v\): the RGB policy given the true speed should match the event policy. In (9) the oracles separate the two factors on `multi` and `dual`. Supplying \(q_t\) removes the error in \(\iota\); supplying \(v\) removes the error in \(\kappa\). Once \(q_t\) is given, the belt bit \(\beta(\iota)\) on `dual` adds nothing.

For a method that predicts \(\Delta_h\), (5) is the geometric check on these episodes. Every split uses a straight belt, so the four displacements should be colinear and proportional to the horizon.

# DynaDVS-0

DynaDVS-0 is the event policy we evaluate on DynaBench. It reads the statistic \(\sigma=(\iota,\kappa)\) from the platform's RGB frames and head-camera events. The RGB pathway is VLA-Adapter Pro: a Prismatic VLM reads the instruction, the head image, and the wrist image, and a 24-block bridge turns the per-layer hidden states into an absolute joint chunk of length \(H=12\) and dimension \(7\). Events do not enter the VLM. They enter the bridge as two readouts of the head-camera stream. The wrist event stream is recorded in DynaBench and is unused by this policy. Figure 1 shows the split.

![DynaDVS-0. The VLM reads RGB and language. Head events are binned into a volume, then read as a center and as four displacements before the 24-block bridge.](figures/dynadvs0_architecture.svg)

**Figure 1.** DynaDVS-0. The VLM reads the instruction and the two RGB frames. The head-camera events become the volume \(V\), then the tokens \(Z\). The center \(\hat q\) is predicted from the action state and proprioception. The four displacements are pooled from \(Z\) before \(\hat q\) is added. The bridge attends to the shifted tokens \(\tilde Z\) and to the displacement tokens \(F\).

## Event volume

At a control step the head-camera events on \((t-\tau,t]\), with \(\tau=0.4\,\mathrm{s}\), are binned into a polarity–time volume

$$
V\in\mathbb{R}^{2\times 8\times 32\times 32}.
\tag{14}
$$

The first axis is polarity, \(p=+1\) and \(p=-1\) from (13). The second axis is eight equal time bins. The last two axes are a \(32\times 32\) image grid. Each bin stores \(\log(1+c)\) for the event count \(c\) in that cell. Two convolutions, with spatial stride 2 and then temporal stride 2, reduce \(V\) to a \(4\times 16\times 16\) feature grid. One token is kept per cell,

$$
Z=\mathrm{Enc}(V)\in\mathbb{R}^{1024\times d},
$$

and a cell is valid when any event fell in its receptive field. An empty volume keeps a single zero token so the bridge still runs.

## Selection and motion

The two factors of \(\sigma\) are read by different heads.

The current center is the image location of \(\iota\). It is predicted from the VLM action state and proprioception, not from \(V\). Let \(\bar h\) be the mean of the last action-layer hidden state and \(x_t\in\mathbb{R}^7\) the right-arm state. A small residual network maps their concatenation through a sigmoid,

$$
\hat q_t=\mathrm{Center}(\bar h, x_t)\in[0,1]^2.
\tag{15}
$$

The supervision is the annotated target center \(q_t\), which is \(p^{(\iota)}_t\) in the image. On `block` and `rand_speed` this center is the only body. On `multi` and `dual` it is the body named by \(g\).

The motion parameter \(\kappa\) is read only from the event tokens. Before \(\hat q_t\) is added, the valid tokens are pooled and a linear head regresses four image-plane displacements,

$$
\hat\Delta_h=\psi(Z),\qquad h\in\{4,8,12,16\}.
\tag{16}
$$

These are the coordinate form of \(\kappa\) in (5): on (3) the four points are colinear and evenly spaced. Because the pool happens before the center is added, \(\psi\) cannot satisfy (16) by copying \(\hat q_t\).

The center is then broadcast onto the tokens the bridge reads,

$$
\tilde Z=Z+W_q\,\mathrm{stop}(\hat q_t),
\tag{17}
$$

where \(\mathrm{stop}\) blocks gradients, so the displacement loss does not train the center head through \(Z\). Each displacement is mapped by a two-layer projector into a bridge token, giving \(F=\mathrm{Proj}(\hat\Delta)\in\mathbb{R}^{4\times d}\). Figure 2 shows this order on a straight belt.

![Step 1 pools the event tokens into four future shifts before the center is added. Step 2 places those shifts on a straight belt.](figures/dynadvs0_readouts.svg)

**Figure 2.** The displacement head reads the event tokens before the current center is added, so the four future shifts are a readout of motion rather than a copy of the center. On the straight belt the shifts are colinear and evenly spaced.

## Bridge

Each of the 24 blocks attends from the action queries to four groups of keys. The groups are the block's own action state, the adapter state, the task state at that layer, and the shared event tokens \(\tilde Z\). The adapter state is the concatenation of the VLM action hidden state, the proprioceptive token, and \(F\). The task scores keep the original tanh gate. The event scores have their own gate, initialized at \(\tanh(2)\approx 0.96\),

$$
\alpha_e=\tanh(\gamma_e)\,q^\top k(\tilde Z).
\tag{18}
$$

Invalid event cells are masked out of the softmax. The future tokens \(F\) sit with proprioception, outside \(\gamma_e\), so a closed event gate still leaves \(\hat\Delta_h\) visible to the action chunk. The block then applies the residual feed-forward layer and the next block repeats the same \(\tilde Z\) and \(F\) with the next VLM layer. Figure 5 draws one block.

![One bridge block. Four scores enter a single softmax, then a residual MLP.](figures/dynadvs0_bridge.svg)

**Figure 5.** One of the 24 bridge blocks. The query is the 12-step action chunk. The four scores are the chunk itself, \(\tanh(g)\,q^{\top}k(h_t)\) with \(g\) initialized at 0, \(\tanh(\gamma_e)\,q^{\top}k(\tilde Z)\) after empty cells are removed, and \(q^{\top}k(h_a,x,F)\) with no gate. One softmax reads the values. A residual MLP updates the chunk. The next block takes the next VLM layer; \(\tilde Z\) and \(F\) stay fixed. A linear map after the 24th block yields \(12\times 7\) absolute joints.

## Loss

The chunk, the center, and the displacements are trained together. With \(\lambda=1\),

$$
\mathcal{L}=\|\hat a_{t:t+H-1}-a_{t:t+H-1}\|_1+\|\hat q_t-q_t\|_1+\lambda\sum_{h\in\{4,8,12,16\}}\|\hat\Delta_h-\Delta_h\|_1.
\tag{19}
$$

A center or a displacement whose annotation is missing, because the target leaves the image, is dropped from the sum. The action term is the VLA-Adapter regression on the \(H=12\) absolute joint targets.

Under the statistic, (15) is \(\iota\) and (16) is \(\kappa\). On `rand_speed` the four displacements are a sufficient readout of \(v\). On `multi` and `dual` the center has to bind the named body before (17), because (16) pools every valid cell and therefore mixes the other objects.

# Experiments

In this study, we fine-tune DynaDVS-0 separately on each DynaBench split. All training runs use four H100 GPUs. The vision-language backbone is a 0.5B Prismatic model (Qwen2.5 with DINOv2 and SigLIP at 224 px). It reads the instruction together with the head and right-wrist RGB frames. LoRA is applied to every linear layer of this backbone. The 24-block action bridge, the proprioceptive projector, and the event heads are trained in the same run. Each split provides 100 demonstrations collected in RoboTwin. We then evaluate the checkpoint in closed loop in the same simulator, on the same UR3e arm and the same split. An episode succeeds when the object named by the instruction is in the named tray, and each split is scored on 100 episodes. The demonstrations are collected under ambient light \(0.5\), one directional light of intensity \(0.5\), and two point lights of intensity \(1\). The low-light rollouts below keep the scene and change only these intensities, to \(0.15\), \(0.15\), and \(0.05\). Below is a table outlining the experimental hyperparameters.

| Item | Value |
|---|---|
| GPUs | 4 \(\times\) H100 |
| Batch size | 16 per GPU, 64 in total |
| Optimizer | AdamW, learning rate \(1\times 10^{-4}\), weight decay \(0.01\) |
| Warmup | 2,000 steps, from \(1\times 10^{-5}\) to \(1\times 10^{-4}\) |
| Gradient clipping | global norm \(1.0\) |
| Precision | bfloat16 |
| LoRA | rank 64, \(\alpha=128\), dropout 0 |
| Images | head and right wrist, with image augmentation |
| Action | absolute joints, chunk \(12\times 7\), L1 loss |
| Events | head camera, window \(0.4\,\mathrm{s}\), \(\lambda=1\) in (19) |
| Training steps | `block` 60,000; `rand_speed` 40,000; `multi` 100,000; `dual` 60,000 |
| Evaluation | 100 closed-loop episodes per split |

**Table 2.** Training and evaluation hyperparameters of DynaDVS-0. The step counts are those of the `_2` launch scripts. Checkpoints are written every 5,000 steps.

The section then reports three results. Table 3 is closed-loop success against RGB policies. The following subsection assigns a gap to \(\iota\) or to \(\kappa\), by the oracles in (7)–(9) and by the two heads in (15)–(16). The last subsection is the paired change under the lowered lights, on the same checkpoints as Table 3. Both event cameras stay on in that comparison, with \(C_+=C_-=0.2\). No policy is fine-tuned on the lowered lights.

## Comparison on the four splits

OpenVLA, CogACT, \(\pi_{0.5}\), and VLA-Adapter are trained on the same demonstrations and scored by the same rule. They see the instruction and RGB. VLA-Adapter also sees proprioception. It is the RGB pathway of DynaDVS-0, so that row is \(\pi_R\). These four policies do not read events, and they are not given \(v\) or \(q_t\).

| Policy | block | rand_speed | multi | dual |
|---|---|---|---|---|
| OpenVLA |  |  |  |  |
| CogACT |  |  |  |  |
| \(\pi_{0.5}\) |  |  |  |  |
| VLA-Adapter (\(\pi_R\)) |  |  |  |  |
| DynaDVS-0 (\(\pi_E\)) |  |  |  |  |

**Table 3.** Closed-loop success on the four splits. An entry is the fraction of episodes that place the named object in the named tray.

`block` holds the speed fixed. Equation (2) says the current position is enough, and (7) says this column should agree across rows. A lead for DynaDVS-0 there does not show that events recovered a motion parameter: \(\kappa\) is empty. On the other three columns the speed is drawn once per episode, and one RGB frame does not identify it. A lead there is the term (8) and (9) assign to \(\kappa\), together with the selection error on `multi` and `dual`. OpenVLA, CogACT, and \(\pi_{0.5}\) test whether that lead is shared by RGB policies other than VLA-Adapter.

## Where the gap comes from

The episodes are the ones behind Table 3. Oracles add a logged quantity to VLA-Adapter and leave DynaDVS-0 unchanged. Readout removals stay inside DynaDVS-0. Both checks use the factors already named in Table 1.

| Split | Rows | What closes the gap |
|---|---|---|
| block | \(\pi_R\), \(\pi_E\) | (7): nothing further; the two already agree |
| rand_speed | \(\pi_R\), \(\pi_R(v)\), \(\pi_E\) | (8): the logged speed \(v\) |
| multi | \(\pi_R\), \(\pi_R(q_t)\), \(\pi_R(v)\), \(\pi_R(q_t,v)\), \(\pi_E\) | (9): \(q_t\) and \(v\) together |
| dual | the same five rows | (9): \(q_t\) already fixes the belt side |

**Table 4.** Oracle rows for the VLA-Adapter column of Table 3. \(v\) is the belt speed logged with the episode. \(q_t\) is the annotated target center.

On `rand_speed`, a \(\pi_R(v)\) that stays below \(\pi_E\) means the event pathway is using more than the speed. On `multi` and `dual`, \(q_t\) removes the error in \(\iota\) and \(v\) removes the error in \(\kappa\). A single oracle leaves the other factor unknown. Only the row with both should meet \(\pi_E\).

The readout check asks which head carried the factor. `block` is omitted: (7) does not require either head.

| Variant | Removed | Expected change against full \(\pi_E\) |
|---|---|---|
| full \(\pi_E\) | nothing | the DynaDVS-0 row of Table 3 |
| no displacement | \(F\) and the sum over \(h\) in (19) | down on `rand_speed`, `multi`, and `dual` |
| no center | (17) and the center term in (19) | down on `multi` and `dual`; held on `rand_speed` |
| volume masked | \(\tilde Z\) masked, \(F\) kept | held on `rand_speed` when (16) already carries \(v\) |

**Table 5.** One head removed from DynaDVS-0. Success is the tray rate in Table 3.

Removing \(F\) takes the coordinate form of \(\kappa\) out of the bridge. Those tokens sit with proprioception, outside the event gate, so \(\tilde Z\) can remain and the speed term is still gone. Removing the center leaves \(\iota\) unlabeled. On `rand_speed` one body is on the belt, so the rate should stay. On `multi` and `dual` the pool in (16) mixes every valid cell, and the rate should fall. Masking \(\tilde Z\) while keeping \(F\) asks whether the four displacement tokens are enough for the chunk. A drop on that row, with the full model held fixed, means the bridge is reading the volume for a quantity that (16) did not put into \(F\).

The same episodes also report the center L1 and the displacement L1 from (19), for \(h\in\{4,8,12,16\}\). Equation (5) asks that the four vectors be colinear and that their lengths scale with the horizon. A chunk can place the object and still fail (5). On `multi` and `dual` the two L1 numbers are read together: a small displacement error with a large center error means \(\psi\) followed a body other than \(\iota\). The scalar event rate is not another input. Figures 3 and 4 show that one frame's count does not determine \(v\).

## Low light

Table 6 has the rows and the splits of Table 3, with one column for the standard lights and one for the lowered lights. The number in the text is lowered minus standard. The checkpoints are those of Table 3.

A static dimming shifts the RGB frame. After the log-luminance reference in (13) moves to the new level, later events come from motion across \(C_+\) and \(C_-\). An RGB row can lose success because the appearance changed. For DynaDVS-0, a drop in the `block` column is a failure of its RGB pathway, which (7) says is sufficient on that split. A drop on the other three columns, with `block` held, means the lowered lights removed the speed signal in the volume.
