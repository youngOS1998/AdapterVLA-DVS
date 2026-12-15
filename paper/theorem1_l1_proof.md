# 定理 1：可分 L1 风险下悬停是严格最优解

观测记为 \(O\)。在 \(O=o\) 的条件下，模型预测未来 \(K\) 步动作。第 \(k\) 步为 \((Q_k,G_k)\)，其中

$$
Q_k=\bigl(Q_k^{(1)},\ldots,Q_k^{(d)}\bigr)\in\mathbb{R}^{d}
$$

是关节，\(G_k\) 是夹爪。本文 \(K=12\)，\(d=6\)。夹爪取值 \(G_k=1\) 表示张开，\(G_k=0\) 表示闭合。

可分 L1 风险为

$$
\mathcal{R}(\pi\mid o)
=\mathbb{E}\!\left[
\frac{1}{K(d+1)}
\sum_{k=0}^{K-1}
\left(
\sum_{j=1}^{d}\lvert Q_k^{(j)}-\hat Q_k^{(j)}\rvert
+\lvert G_k-\hat G_k\rvert
\right)
\,\middle|\,
O=o
\right].
\tag{1}
$$

预测 \(\pi\) 的各坐标只是 \(o\) 的函数。期望只对示教动作求。

**假设 A（闭合一次并保持）。** 存在

$$
\tau\in\{0,1,\ldots,K-1,\infty\},
$$

使得 \(k<\tau\) 时 \(G_k=1\)，\(k\ge\tau\) 时 \(G_k=0\)。\(\tau=\infty\) 表示这 \(K\) 步始终张开。因此

$$
p_k(o):=P(G_k=0\mid O=o)=P(\tau\le k\mid O=o),
$$

并且

$$
p_0(o)\le p_1(o)\le\cdots\le p_{K-1}(o).
$$

**条件 B（承诺在该观测上是少数）。** \(p_{K-1}(o)<1/2\)。结合上面的单调性，每一步都有 \(p_k(o)<1/2\)。

## 引理 1（标量 L1 的最小点是中位数）

设 \(Z\) 为可积的实值随机变量，\(m\in\mathbb{R}\)。\(m\) 最小化 \(a\mapsto\mathbb{E}\lvert Z-a\rvert\)，当且仅当

$$
P(Z\le m)\ge\frac12,\qquad P(Z\ge m)\ge\frac12.
\tag{2}
$$

这样的 \(m\) 称为 \(Z\) 的一个中位数。于是对任意 \(a\in\mathbb{R}\)，

$$
\mathbb{E}\lvert Z-a\rvert-\mathbb{E}\lvert Z-m\rvert\ge 0,
$$

并且等号不成立时 \(a\) 不是中位数。等价地：\(a\) 不是中位数，则上式严格大于 \(0\)。

**证明。** 先证明积分恒等式。对任意 \(z\in\mathbb{R}\) 和任意 \(a<b\)，

$$
\lvert z-b\rvert-\lvert z-a\rvert
=\int_a^b\bigl(2\cdot\mathbf{1}_{\{z\le t\}}-1\bigr)\,dt.
\tag{3}
$$

分三段核对。

1. 若 \(z\le a\)，则左边为 \((b-z)-(a-z)=b-a\)。右边被积函数恒为 \(1\)，积分等于 \(b-a\)。
2. 若 \(z\ge b\)，则左边为 \((z-b)-(z-a)=a-b\)。右边被积函数恒为 \(-1\)，积分等于 \(a-b\)。
3. 若 \(a<z<b\)，则左边为 \((b-z)-(z-a)=a+b-2z\)。右边在 \([a,z]\) 上被积函数为 \(-1\)，积分为 \(-(z-a)\)；在 \([z,b]\) 上被积函数为 \(1\)，积分为 \(b-z\)。两者相加为 \(a+b-2z\)。

对 \(Z\) 取期望。积分区间有限，且 \(Z\) 可积，Fubini 定理给出

$$
\mathbb{E}\lvert Z-b\rvert-\mathbb{E}\lvert Z-a\rvert
=\int_a^b\bigl(2P(Z\le t)-1\bigr)\,dt.
\tag{4}
$$

**充分性。** 设 \(m\) 满足式 (2)，任取 \(a<m\)。对一切 \(t<m\)，

$$
P(Z\le t)\le P(Z<m)=1-P(Z\ge m)\le\frac12.
$$

因此式 (4) 在区间 \([a,m]\) 上的被积函数不大于 \(0\)，从而

$$
\mathbb{E}\lvert Z-m\rvert-\mathbb{E}\lvert Z-a\rvert\le 0,
$$

即 \(\mathbb{E}\lvert Z-m\rvert\le\mathbb{E}\lvert Z-a\rvert\)。再任取 \(b>m\)。对一切 \(t>m\)，

$$
P(Z\le t)\ge P(Z\le m)\ge\frac12.
$$

式 (4) 在 \([m,b]\) 上的被积函数不小于 \(0\)，从而 \(\mathbb{E}\lvert Z-b\rvert\ge\mathbb{E}\lvert Z-m\rvert\)。所以 \(m\) 是最小点。

**必要性。** 设 \(m\) 是最小点。

若 \(P(Z\le m)<1/2\)，分布函数右连续，故存在 \(b>m\)，使得一切 \(t\in[m,b]\) 都满足 \(P(Z\le t)<1/2\)。式 (4) 的被积函数在 \([m,b]\) 上严格为负，积分严格为负，于是

$$
\mathbb{E}\lvert Z-b\rvert<\mathbb{E}\lvert Z-m\rvert,
$$

与 \(m\) 是最小点矛盾。

若 \(P(Z\ge m)<1/2\)，则

$$
P(Z<m)=1-P(Z\ge m)>\frac12.
$$

分布函数不减，且左极限 \(P(Z<m)\) 严格大于 \(1/2\)，故存在 \(a<m\)，使得一切 \(t\in[a,m)\) 都满足 \(P(Z\le t)>1/2\)。式 (4) 给出

$$
\mathbb{E}\lvert Z-m\rvert-\mathbb{E}\lvert Z-a\rvert
=\int_a^m\bigl(2P(Z\le t)-1\bigr)\,dt>0,
$$

即 \(\mathbb{E}\lvert Z-a\rvert<\mathbb{E}\lvert Z-m\rvert\)，与 \(m\) 是最小点矛盾。

因此最小点必须满足式 (2)。又因为最小点恰好是满足式 (2) 的那些数，任何不是中位数的 \(a\) 都不能达到最小值，对应的期望绝对误差严格大于 \(\mathbb{E}\lvert Z-m\rvert\)。∎

## 引理 2（夹爪坐标的最小点是张开）

固定步号 \(k\)，并略去 \(o\)。设 \(P(G_k=0)=p_k<1/2\)。则

$$
a\mapsto\mathbb{E}\lvert G_k-a\rvert
$$

在实数轴上的唯一最小点是 \(a=1\)。当预测落在 \([0,1]\) 内时，

$$
\mathbb{E}\lvert G_k-a\rvert-\mathbb{E}\lvert G_k-1\rvert=(1-2p_k)(1-a).
\tag{5}
$$

只要 \(a<1\)，右边就严格为正。

**证明。** \(G_k\) 只取 \(0\) 和 \(1\)，所以

$$
L(a):=\mathbb{E}\lvert G_k-a\rvert
=(1-p_k)\,\lvert 1-a\rvert+p_k\,\lvert a\rvert.
$$

**情形 1：** \(a\in[0,1]\)。此时 \(\lvert 1-a\rvert=1-a\)，\(\lvert a\rvert=a\)，故

\begin{align*}
L(a)
&=(1-p_k)(1-a)+p_k\,a \\
&=(1-p_k)-(1-p_k)a+p_k\,a \\
&=(1-p_k)-(1-2p_k)\,a.
\end{align*}

与 \(a=1\) 相减：

\begin{align*}
L(a)-L(1)
&=\bigl[(1-p_k)-(1-2p_k)\,a\bigr]
-\bigl[(1-p_k)-(1-2p_k)\cdot 1\bigr] \\
&=(1-p_k)-(1-2p_k)\,a-(1-p_k)+(1-2p_k) \\
&=(1-2p_k)-(1-2p_k)\,a \\
&=(1-2p_k)(1-a).
\end{align*}

由 \(p_k<1/2\) 得 \(1-2p_k>0\)。因此 \(a\in[0,1)\) 时 \(L(a)>L(1)\)，\(a=1\) 时两者相等。\(a=1\) 是 \([0,1]\) 上的唯一最小点。

**情形 2：** \(a>1\)。真实值 \(0\) 和 \(1\) 都严格小于 \(a\)。对每一个 \(g\in\{0,1\}\)，

$$
\lvert g-a\rvert-\lvert g-1\rvert=(a-g)-(1-g)=a-1.
$$

对 \(G_k\) 取期望，得到 \(L(a)-L(1)=a-1>0\)。

**情形 3：** \(a<0\)。真实值 \(0\) 和 \(1\) 都严格大于 \(a\)。对每一个 \(g\in\{0,1\}\)，

$$
\lvert g-a\rvert-\lvert g-0\rvert=(g-a)-g=-a.
$$

取期望得到 \(L(a)-L(0)=-a>0\)，即 \(L(a)>L(0)\)。而 \(0\in[0,1)\)，情形 1 已经给出 \(L(0)>L(1)\)。因此 \(L(a)>L(1)\)。

三种情形合起来，\(a=1\) 是 \(\mathbb{R}\) 上的唯一最小点。∎

## 定理 1

在假设 A 与条件 B 下，令 \(\pi^{\star}\) 满足：

- 每一个关节坐标 \(\hat Q_k^{(j)\star}\) 是 \(Q_k^{(j)}\mid O=o\) 的一个条件中位数；
- 每一步夹爪预测为 \(\hat G_k^{\star}=1\)，\(k=0,\ldots,K-1\)。

则对任意预测 \(\pi\)，

$$
\mathcal{R}(\pi\mid o)\ge\mathcal{R}(\pi^{\star}\mid o).
\tag{6}
$$

等号成立，当且仅当 \(\pi\) 的每一个关节坐标都是相应的条件中位数，并且每一步都有 \(\hat G_k=1\)。特别地，只要存在某一步，\(\pi\) 以正概率输出 \(\hat G_k=0\)，式 (6) 就是严格不等式。

**证明。** 式 (1) 中的系数 \(1/(K(d+1))\) 是正的常数。它不改变最小点，也不改变不等号的方向。记去掉该常数后的风险为 \(\widetilde{\mathcal{R}}\)。绝对值和的期望等于期望之和：

\begin{align*}
\widetilde{\mathcal{R}}(\pi\mid o)
&=\sum_{k=0}^{K-1}\sum_{j=1}^{d}
\mathbb{E}\!\left[\lvert Q_k^{(j)}-\hat Q_k^{(j)}\rvert\mid O=o\right] \\
&\quad+\sum_{k=0}^{K-1}
\mathbb{E}\!\left[\lvert G_k-\hat G_k\rvert\mid O=o\right].
\tag{7}
\end{align*}

式 (7) 共有 \(K(d+1)\) 项。每一项只含有一个标量预测：关节项只含 \(\hat Q_k^{(j)}\)，夹爪项只含 \(\hat G_k\)。某一个预测不出现在任何其他项中。因此总和的最小值等于各项最小值之和；某一项上多出来的损失，不能被另一项的负超额抵消，因为每一项相对 \(\pi^{\star}\) 的超额都不会是负数。下面逐项比较 \(\pi\) 与 \(\pi^{\star}\)。

**关节项。** 固定 \((k,j)\)。引理 1 说明

$$
\hat q\mapsto
\mathbb{E}\!\left[\lvert Q_k^{(j)}-\hat q\rvert\mid O=o\right]
$$

的最小点恰好是条件中位数，并且任何不是中位数的预测都有严格正的超额。\(\pi^{\star}\) 在这一项取的是一个条件中位数，所以

$$
\mathbb{E}\!\left[\lvert Q_k^{(j)}-\hat Q_k^{(j)}\rvert\mid o\right]
-
\mathbb{E}\!\left[\lvert Q_k^{(j)}-\hat Q_k^{(j)\star}\rvert\mid o\right]
\ge 0.
\tag{8}
$$

\(\hat Q_k^{(j)}\) 不是条件中位数时，式 (8) 严格大于 \(0\)。

**夹爪项。** 固定 \(k\)。由假设 A，

$$
p_k(o)=P(\tau\le k\mid O=o)\le P(\tau\le K-1\mid O=o)=p_{K-1}(o).
$$

条件 B 给出 \(p_{K-1}(o)<1/2\)，因此 \(p_k(o)<1/2\)。引理 2 说明这一项在实数轴上的唯一最小点是 \(\hat G_k=1\)。\(\pi^{\star}\) 的预测正是 \(1\)。

设 \(\pi\) 在该步的预测为 \(a_k\)。若 \(a_k\in[0,1]\)，式 (5) 给出超额

$$
(1-2p_k(o))\,(1-a_k).
\tag{9}
$$

这里 \(1-2p_k(o)>0\)。故 \(a_k=1\) 时超额为 \(0\)，\(a_k<1\) 时超额严格大于 \(0\)。特别地，\(a_k=0\) 时超额等于 \(1-2p_k(o)>0\)。若 \(a_k\notin[0,1]\)，引理 2 的情形 2 和情形 3 同样给出严格正的超额。

**求和。** 将式 (8) 与各夹爪超额相加：

$$
\widetilde{\mathcal{R}}(\pi\mid o)-\widetilde{\mathcal{R}}(\pi^{\star}\mid o)
$$

等于这 \(K(d+1)\) 个超额之和。每一项都大于或等于 \(0\)，所以总和非负。再乘回正的系数 \(1/(K(d+1))\)，得到式 (6)。

等号要求每一个超额都等于 \(0\)。关节项超额为 \(0\)，当且仅当该坐标是条件中位数。夹爪项超额为 \(0\)，当且仅当 \(\hat G_k=1\)。因此等号成立，当且仅当 \(\pi\) 与定理中对 \(\pi^{\star}\) 的两条要求一致。

若存在某一步，\(\pi\) 以正概率输出 \(\hat G_k=0\)，则这一步的条件超额至少为

$$
\bigl(1-2p_k(o)\bigr)\,P(\hat G_k=0\mid O=o)>0.
$$

关节各项的超额仍然非负，不能抵消这一正数。故式 (6) 严格成立。∎

## 归一化之后的形式

训练时夹爪标签可以先做逐维仿射变换。张开和闭合仍对应两个不同的常数 \(u>v\)：取到 \(u\) 的概率为 \(1-p_k\)，取到 \(v\) 的概率为 \(p_k\)。引理 2 的代数改为：当 \(a\in[v,u]\) 时，

\begin{align*}
L(a)
&=(1-p_k)(u-a)+p_k(a-v) \\
&=(1-p_k)u-p_k v-(1-2p_k)\,a.
\end{align*}

于是

$$
L(a)-L(u)=(1-2p_k)(u-a).
$$

\(p_k<1/2\) 时斜率 \(-(1-2p_k)\) 仍为负，唯一最小点仍是张开原子 \(a=u\)。预测成闭合原子 \(a=v\) 的超额为 \((1-2p_k)(u-v)>0\)。\(a\notin[v,u]\) 时，预测落在两个真实值的同一侧，向区间内移动会同时减小两个绝对误差，因此最小点不会落在区间外。

定理 1 的证明把夹爪项的超额从式 (9) 换成 \((1-2p_k(o))(u-a_k)\) 即可。条件 B 下，任何输出闭合的预测，风险仍然严格大于全程张开的预测。逐维归一化不改变本定理的结论。
