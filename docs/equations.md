# The equations behind the code

The comments in the code point to these numbers. The numbering comes from the research notebooks in which the solvers were developed.
Only the equations that the code uses, and what is needed to read them, are listed here, so the numbers have gaps.
Where a formula was derived for this project instead of taken from the literature, the text says so ("I"/"my own": this was worked out by Claude, see the README).

## Units

All lengths are in units of the Schwarzschild radius $r_s=2GM/c^2$, also for rotating holes:

```math
\rho=\frac{r}{r_s},\qquad x=\frac{\omega r_s}{c}=\frac{r_sE}{\hbar c},\qquad \mu=\frac{mc\,r_s}{\hbar},\qquad a=\frac{a_*}2 .
\tag{5797}
```

$\Gamma$ is the share of a wave that passes the barrier. $\ell$ (or $j$) is the total angular momentum of the wave and $m$ its part along the axis.
$k=\sqrt{x^2-\mu^2}$ is the wave number far away, $K=(\rho^2+a^2)x-am$, and $K_\pm$ is its value at $\rho_\pm$.

## Holes at rest: one equation for every spin

### The common form

With the inverse radius $u$ and the tortoise coordinate $\rho_*$

```math
u=\frac{1}{\rho},\qquad f=1-u,\qquad \frac{d}{d\rho_*}=f\,\frac{d}{d\rho}
\tag{5800}
```

every spin has the same form, with five constant $2\times2$ matrices:

```math
\frac{dY}{d\rho_*}=A(u)\,Y,\qquad A(u)=A_0+A_1u+A_2u^2+A_3u^3+A_4u^4 .
\tag{5801}
```

### Spins 0, 1 and 2

The radial function obeys a wave equation with a barrier $V$. For a massive scalar
and for massless spin 1 and 2 (the Regge–Wheeler result),

```math
\frac{d^2\psi}{d\rho_*^2}+(x^2-V)\psi=0,\qquad
V=(1-u)\left[\mu^2+Lu^2+\sigma u^3\right],\quad L=\ell(\ell+1),\ \sigma=1-s^2 .
\tag{5802}
```

Multiply out the bracket:

```math
\begin{aligned}
V&=\mu^2+Lu^2+\sigma u^3-\mu^2u-Lu^3-\sigma u^4\\
 &=\mu^2-\mu^2u+Lu^2+(\sigma-L)u^3-\sigma u^4 .
\end{aligned}
\tag{5803}
```

Now name the slope, $P=d\psi/d\rho_*$. The second-order equation becomes two first-order ones:

```math
Y=\begin{pmatrix}\psi\\P\end{pmatrix},\qquad
\frac{d\psi}{d\rho_*}=P,\qquad \frac{dP}{d\rho_*}=(V-x^2)\,\psi .
\tag{5804}
```

### Spin ½

The Dirac equation separates into two real functions $F$ and $G$, with $\kappa=\pm(j+\tfrac12)$:

```math
\frac{dF}{d\rho_*}=\sqrt f\,\kappa u\,F-(x-\mu\sqrt f)\,G,\qquad
\frac{dG}{d\rho_*}=-\sqrt f\,\kappa u\,G+(x+\mu\sqrt f)\,F .
\tag{5805}
```

With $a=F+iG=\sqrt f\,\hat a$ and $b=F-iG$ the roots disappear (here $a$ is not the rotation):

```math
\frac{d\hat a}{d\rho_*}=\left(ix-\frac{u^2}{2}\right)\hat a+(\kappa u+i\mu)\,b,\qquad
\frac{db}{d\rho_*}=-ix\,b+(1-u)(\kappa u-i\mu)\,\hat a .
\tag{5810}
```

### The conserved flux

```math
J=Y^\dagger H Y,\qquad H=H_0+H_1u,\qquad
\frac{dJ}{d\rho_*}=Y^\dagger\left(A^\dagger H+HA+\frac{dH}{d\rho_*}\right)Y=0 .
\tag{5811}
```

### A series at the horizon

Let $z=\rho-1$ be the distance from the horizon. With $f=z/\rho$, multiply (5801) by $\rho^4$:

```math
\frac{z}{\rho}\frac{dY}{dz}=\sum_{k=0}^4\frac{A_k}{\rho^k}\,Y
\quad\Longrightarrow\quad
z\rho^3\,\frac{dY}{dz}=\sum_{k=0}^{4}A_k\,\rho^{4-k}\,Y .
\tag{5813}
```

Both sides now contain only polynomials. Write them in powers of $z$:

```math
z\rho^3=\sum_{j=1}^{4}P_jz^j,\qquad \sum_kA_k\rho^{4-k}=\sum_{j=0}^{4}B_jz^j .
\tag{5814}
```

The falling wave behaves as $e^{-ix\rho_*}\sim z^{-ix}$, so pull that factor out:

```math
Y=z^{-ix}\sum_{n=0}^\infty C_nz^n,\qquad
z\frac{dY}{dz}=z^{-ix}\sum_n(n-ix)\,C_nz^n .
\tag{5815}
```

Collect the terms with $z^n$. Since $P_1=1$, this gives $C_n$ from the four before it:

```math
\left[(n-ix)-B_0\right]C_n=\sum_{j=1}^{4}\left[B_j-(n-j-ix)\,P_{j+1}\right]C_{n-j},
\qquad P_5=0 .
\tag{5816}
```

### Walking outwards

The horizon series stops converging at $z=1$, because of the singularity at $r=0$. From any
other point $\rho_0$ we use an ordinary Taylor series in $t=\rho-\rho_0$. The same polynomials
are now expanded about $\rho_0$, and $P_0=(\rho_0-1)\rho_0^3$ is no longer zero:

```math
Y=\sum_nC_nt^n,\qquad \left(\sum_{j=0}^4P_jt^j\right)\frac{dY}{dt}=\left(\sum_{j=0}^4B_jt^j\right)Y .
\tag{5817}
```

Collecting $t^{n-1}$ gives

```math
nP_0\,C_n=\sum_{j=0}^{4}\left[B_j-(n-1-j)\,P_{j+1}\right]C_{n-1-j}.
\tag{5818}
```

### What an outgoing wave looks like

Far out we need only the ratio $g=Y_2/Y_1$ of a purely outgoing wave. Differentiate the ratio
and insert (5801), with $A_{pq}$ the entries of $A$:

```math
\frac{dg}{d\rho_*}=\frac{Y_2'}{Y_1}-g\,\frac{Y_1'}{Y_1}
=A_{21}+(A_{22}-A_{11})\,g-A_{12}\,g^2 .
\tag{5819}
```

The wave oscillates, but its ratio $g$ changes slowly. So treat $dg/d\rho_*$ as a small
correction and solve the quadratic equation. With $h=\tfrac12(A_{11}-A_{22})$ and $\lambda=h+A_{12}\,g$,

```math
A_{12}\,g^2+2h\,g=A_{21}-\frac{dg}{d\rho_*}
\quad\Longrightarrow\quad
\lambda^2=h^2+A_{12}\left(A_{21}-\frac{dg}{d\rho_*}\right).
\tag{5820}
```

The outgoing wave is the root with $\mathrm{Im}\,\lambda>0$. Then $g$ follows without subtracting
nearly equal numbers, because

```math
g\,(\lambda+h)=A_{12}\,g^2+2h\,g=A_{21}-\frac{dg}{d\rho_*} .
\tag{5821}
```

Start with $dg/d\rho_*=0$ and repeat, each time using the derivative of the previous $g$:

```math
g_{m+1}=\frac{A_{21}-dg_m/d\rho_*}{\lambda_{m+1}+h} .
\tag{5822}
```

### The transmission

With $W=(1,g)$ as the outgoing wave, the outgoing flux is

```math
O=\frac{\left|W^\dagger HY\right|^2}{W^\dagger HW} .
\tag{5823}
```

The flux $T$ that falls into the hole is known from $C_0$, and what comes in equals what goes out plus what falls in:

```math
\Gamma=\frac{T}{T+O},\qquad R=\frac{O}{T+O},\qquad T=\left|C_0^\dagger\,H(1)\,C_0\right| .
\tag{5824}
```

### Slow spin-½ particles

In (5810) the far matrix has entries $\pm ix$ and $\pm i\mu$, and the momentum appears only as
the small difference $q^2=x^2-\mu^2$. When $x\approx\mu$ that difference is lost in rounding. Use the sum and the difference of the two components instead:

```math
Z_1=\hat a+b,\qquad Z_2=\hat a-b,\qquad
\hat a=\tfrac12(Z_1+Z_2),\quad b=\tfrac12(Z_1-Z_2) .
\tag{5825}
```

Add and subtract the two equations in (5810), one power of $u$ at a time:

```math
\begin{aligned}
u^0:&\quad ix\hat a+i\mu b\;\pm\;(-ixb-i\mu\hat a)
 &&\Rightarrow\; Z_1'=i(x-\mu)Z_2,\qquad Z_2'=i(x+\mu)Z_1\\
u^1:&\quad \kappa b\;\pm\;(\kappa+i\mu)\hat a
 &&\Rightarrow\; Z_1'=\kappa Z_1+\tfrac{i\mu}{2}(Z_1+Z_2),\quad
 Z_2'=-\kappa Z_2-\tfrac{i\mu}{2}(Z_1+Z_2)\\
u^2:&\quad -\tfrac12\hat a\;\pm\;(-\kappa\hat a)
 &&\Rightarrow\; Z_1'=-\tfrac{2\kappa+1}{4}(Z_1+Z_2),\quad
 Z_2'=\tfrac{2\kappa-1}{4}(Z_1+Z_2)
\end{aligned}
\tag{5826}
```

Now $x-\mu$ is computed once, directly, and nothing is lost. The flux becomes

```math
J=(1-u)|\hat a|^2-|b|^2=\tfrac12\left(Z_1^*Z_2+Z_2^*Z_1\right)-\tfrac u4\,|Z_1+Z_2|^2 .
\tag{5827}
```

### The sum over all waves

For a hole at rest the temperature is $T=1/(4\pi)$ in our units. The emission is the sum over all waves times the thermal factor:

```math
Q_s(x)=\frac{1}{e^{4\pi x}-(-1)^{2s}}\sum_{\ell}(2\ell+1)\,\Gamma_\ell(x),\qquad x=\frac{2GME}{\hbar c^5} .
\tag{5834}
```

The power radiated per spin state follows by adding up the energy, in units of $\hbar c^2/r_s^2$:

```math
P_s=\frac{1}{2\pi}\int_\mu^\infty x\,Q_s(x)\,dx .
\tag{5835}
```

### The shortcut for the mass

The shortcut uses massless waves and drops the energies below $E=mc^2$:

```math
P_s^{cut}(\mu)=\frac{1}{2\pi}\int_{\mu}^{\infty}x\,Q_s^{(\mu=0)}(x)\,dx .
\tag{5836}
```

### From kilograms and GeV to $x$ and $\mu$

The solvers use dimensionless numbers. A user has a hole of mass $M$ in kilograms and a particle
of energy $E$ and rest energy $mc^2$ in GeV. With $r_s=2GM/c^2$, equation (5797) becomes

```math
x=\frac{r_s\,E}{\hbar c},\qquad \mu=\frac{r_s\,mc^2}{\hbar c},\qquad
kT=\frac{\hbar c}{4\pi r_s}.
\tag{5837}
```

The number of particles emitted per second and per unit of energy, for one spin state, follows from
the sum over waves in (5834) with $d\omega=dE/\hbar$:

```math
\frac{d^2N}{dt\,dE}=\frac{1}{2\pi\hbar}\,
\frac{1}{e^{E/kT}-(-1)^{2s}}\sum_\ell(2\ell+1)\,\Gamma_\ell .
\tag{5838}
```

## Sums and integrals

### Test of the C++ solver

The test program reads the stored precise values and requires, for every wave,

```math
\left|\frac{\Gamma_{\rm C++}}{\Gamma_{\rm precise}}-1\right|\le 10^{-8}.
\tag{5842}
```

### The integral over the energy

For one spin state, (5838) gives the number of particles and the energy per second:

```math
\frac{dN}{dt}=\int_{mc^2}^{\infty}\frac{d^2N}{dt\,dE}\,dE,\qquad
\frac{dE_{\rm tot}}{dt}=\int_{mc^2}^{\infty}E\,\frac{d^2N}{dt\,dE}\,dE .
\tag{5844}
```

### Close to the threshold

For a slow particle the emission changes very quickly when $E$ is close to $mc^2$. With $E=mc^2+\xi\,kT$, the cure is a new variable $s$ in the first part, which puts many
points close to the threshold and makes $v\propto s^{3/2}$ change slowly:

```math
\xi=3s^3,\qquad d\xi=9s^2\,ds,\qquad 0\le s\le1 .
\tag{5845}
```

In each part we then use Gauss-Legendre integration, where the points $t_i$ are the zeros of the Legendre polynomial $P_n$:

```math
\int_a^b F(s)\,ds\approx\frac{b-a}{2}\sum_{i=1}^{n}w_i\,F\!\left(\frac{a+b}{2}+\frac{b-a}{2}\,t_i\right).
\tag{5846}
```

## All particles together, and lifetimes

### Adding up the real particles

A hole emits every kind of particle
at once. With $g_i$ spin states for particle $i$ (including colours and antiparticles), the total power is

```math
P(M)=\alpha(M)\,\frac{\hbar c^6}{G^2M^2},\qquad
\alpha(M)=\sum_i g_i\,p_{s_i}(z_i),\qquad z_i=\frac{m_ic^2}{kT}.
\tag{5847}
```

Here $p_s(z)$ is the power of one spin state in units of $\hbar c^6/(G^2M^2)$. The power comes out of the mass of the hole,
so $\alpha$ also fixes how fast the hole shrinks:

```math
\frac{dM}{dt}=-\frac{P}{c^2}=-\alpha(M)\,\frac{\hbar c^4}{G^2M^2}.
\tag{5848}
```

### Three ways to treat the mass

**The shortcut**, used by BlackHawk 3.0: massless waves, switched off below $E=mc^2$:

```math
p^{(3.0)}_s(z)=\text{(massless power emitted at }E>mc^2).
\tag{5849}
```

**BlackHawk 1.0:** the same, but a hole with $kT<mc^2$ does not emit the particle at all:

```math
p^{(1.0)}_s(z)=\begin{cases}p^{(3.0)}_s(z) & z<1\\ 0 & z\ge1.\end{cases}
\tag{5850}
```

### How long a hole lives

Equation (5848) gives the time a hole needs to shrink from its first mass $M_0$ to nothing. Turning it around,

```math
\tau(M_0)=\frac{G^2}{\hbar c^4}\int_0^{M_0}\frac{M^2}{\alpha(M)}\,dM
=\frac{G^2}{\hbar c^4}\int_{-\infty}^{\ln M_0}\frac{M^3}{\alpha(M)}\,d(\ln M).
\tag{5851}
```

Where $\alpha$ jumps, as in (5852) below, the integral is split at the mass $M_s$ of the jump:

```math
\tau(M_0)=\frac{G^2}{\hbar c^4}\left(\int_0^{M_s}\frac{M^2}{\alpha(M)}\,dM+\int_{M_s}^{M_0}\frac{M^2}{\alpha(M)}\,dM\right).
\tag{6035}
```

Two results are stored as fixed tests of the whole package. With `alpha`, a hole of $10^7$ kg lives for

```math
\tau(10^7\,{\rm kg})=397.342060\ {\rm s},
\tag{6037}
```

and with `alpha_realistic` (5852) the hole that ends today, after 13.786 billion years, began with

```math
M_*=5.226292\times10^{11}\ {\rm kg}.
\tag{6038}
```

The digits are for testing the code. Nature is known less well: the age of the universe alone moves $M_*$ by 0.05%.

### Pions instead of quarks

Free quarks and gluons are wrong for cool holes. So `alpha_realistic` uses a simple combined list:

```math
\alpha_{\rm real}(M)=\begin{cases}\alpha(M)\ \text{with quarks and gluons} & kT>T_s\\
\alpha(M)\ \text{with pions instead} & kT\le T_s,\end{cases}\qquad T_s=0.2\ {\rm GeV}.
\tag{5852}
```

## Rotating holes, no mass

### What changes

**The horizon** shrinks. It is the outer zero of $\Delta$:

```math
\Delta=\rho^2-\rho+a^2=(\rho-\rho_+)(\rho-\rho_-),\qquad \rho_\pm=\tfrac12\left(1\pm\sqrt{1-a_*^2}\right).
\tag{5857}
```

**The temperature** falls, and the horizon turns with angular velocity $\Omega$ (in units of $c/r_s$):

```math
\frac{kT\,r_s}{\hbar c}=\frac{\rho_+-\rho_-}{4\pi\rho_+},\qquad \Omega=\frac{a}{\rho_+}.
\tag{5858}
```

**The thermal factor** depends on $m$, the angular momentum of the wave along the axis of the hole. With
$\tau=kT\,r_s/\hbar c$, one spin state is emitted at the rate

```math
\frac{d^2N}{dt\,dE}=\frac{1}{2\pi\hbar}\sum_{\ell,m}\frac{\Gamma_{\ell m}(x)}{e^{(x-m\Omega)/\tau}\mp1}.
\tag{5859}
```

### Two equations instead of one

Teukolsky showed that a massless wave of spin $s$ still separates into $R(\rho)\,S(\theta)\,e^{im\varphi-i\omega t}$. The radial part is

```math
\Delta^{-s}\frac{d}{d\rho}\!\left(\Delta^{s+1}\frac{dR}{d\rho}\right)
+\left(\frac{K^2-is(2\rho-1)K}{\Delta}+4isx\rho-\lambda\right)R=0,\qquad K=(\rho^2+a^2)x-am.
\tag{5860}
```

The number $\lambda$ comes from the angular part. Without rotation it is simply $\ell(\ell+1)-s(s+1)$. With rotation it depends
on the energy, through $c=ax$:

```math
\frac{1}{\sin\theta}\frac{d}{d\theta}\!\left(\sin\theta\frac{dS}{d\theta}\right)
+\left(c^2\cos^2\theta-2cs\cos\theta-\frac{(m+s\cos\theta)^2}{\sin^2\theta}+s+A\right)S=0,\qquad
\lambda=A+c^2-2mc.
\tag{5861}
```

### How we find A

For $c=0$ the solutions are known functions $Y_\ell$, one for each $\ell=\ell_0,\ell_0+1,\dots$ with $\ell_0=\max(|m|,|s|)$. We write $S$ as
a sum of them. The only new ingredient is what $\cos\theta$ does to a $Y_\ell$: it mixes it with its two neighbours,

```math
C_{\ell\ell}=-\frac{ms}{\ell(\ell+1)},\qquad
C_{\ell,\ell-1}=C_{\ell-1,\ell}=\frac1\ell\sqrt{\frac{(\ell^2-m^2)(\ell^2-s^2)}{4\ell^2-1}}.
\tag{5862}
```

The differential equation then becomes an ordinary eigenvalue problem for a symmetric matrix:

```math
A\ \text{is an eigenvalue of}\quad B_{\ell\ell'}=\left[\ell(\ell+1)-s(s+1)\right]\delta_{\ell\ell'}-c^2\,(C^2)_{\ell\ell'}+2cs\,C_{\ell\ell'}.
\tag{5863}
```

### Step 1: remove the wild part

Next to the horizon the wave going in oscillates infinitely fast. We know this behaviour exactly, so we divide it out:

```math
R=z^{-s-iK_+/d}\,(z+d)^{-s+iK_-/d}\,e^{-ixz}\,y(z),\qquad y(0)=1,\quad K_-=K(\rho_-).
\tag{5866}
```

Put into (5860), nearly everything cancels, and a short equation for the smooth function $y$ remains:

```math
z(z+d)\,y''+\left[(1-s)d-2iK_++\big(2(1-s)-4ix\rho_+\big)z-2ixz^2\right]y'
-\left[\lambda+2s+2ix(1-2s)(\rho_++z)\right]y=0.
\tag{5867}
```

### Step 3: far away

There the solution is a wave going in plus a wave going out,

```math
y\to C\,z^{2s-1}\left(1+\frac{a_1}{z}+\dots\right)+D\,z^{-1+2ix}\,e^{2ixz}\left(1+\frac{b_1}{z}+\dots\right) .
\tag{5868}
```

### Step 4: the transmission

Comparing the energy that enters the hole with the energy sent in (Teukolsky and Press) gives

```math
\Gamma=\frac{N_s}{|C|^2},\qquad N_0=\frac{K_+}{x},\quad N_{1/2}=1,\quad N_1=\frac{x}{K_+},\quad N_2=\frac{x^3}{K_+\,(K_+^2+d^2/4)}.
\tag{5869}
```

This formula contains the superradiance. For $x<m\Omega$ the number $K_+$ is negative, so $\Gamma<0$ for spins 0, 1 and 2:
more comes back than was sent in. For spin 1/2 there is no $K_+$, so $\Gamma$ is always positive. That is Pauli's principle:
a state can hold only one fermion, so a fermion wave can't be amplified. The amplification is

```math
Z=\frac{\text{energy coming back}}{\text{energy sent in}}-1=-\Gamma.
\tag{5870}
```

### Adding up the waves

The hole emits all of them at once. From (5859), the emission of one spin state
at energy $x$ needs only this sum:

```math
Q_s(x,a_*)=\sum_{\ell,m}\frac{\Gamma_{\ell m}(x)}{e^{(x-m\Omega)/\tau}\mp1}.
\tag{5871}
```

A wave also carries angular momentum $m\hbar$ away.

```math
J_s(x,a_*)=\sum_{\ell,m}\frac{m\,\Gamma_{\ell m}(x)}{e^{(x-m\Omega)/\tau}\mp1}.
\tag{5872}
```

### Page's two functions

Page (1976) wrote the losses of a hole with angular momentum $\mathcal J$ as two pure numbers, $f$ for the mass and $g$ for the rotation:

```math
\frac{dM}{dt}=-f(a_*)\,\frac{\hbar c^4}{G^2M^2},\qquad
\frac{d\mathcal J}{dt}=-g(a_*)\,a_*\,\frac{\hbar c^3}{GM}.
\tag{5875}
```

For one spin state our sums give them directly:

```math
f=\frac1{8\pi}\int_0^\infty x\,Q_s\,dx,\qquad g=\frac1{4\pi a_*}\int_0^\infty J_s\,dx.
\tag{5876}
```

For real particles we add them with the number of spin states. Since $a_*\propto\mathcal J/M^2$, the rotation changes with the mass as

```math
\frac{d\ln a_*}{d\ln M}=h(a_*)=\frac{g}{f}-2.
\tag{5877}
```

## Mass and rotation: spin 0 and 1/2

### The two equations

The mass enters the angular part only through $k$, and adds one term to the radial part:

```math
\frac{1}{\sin\theta}\frac{d}{d\theta}\!\left(\sin\theta\frac{dS}{d\theta}\right)
+\left(a^2k^2\cos^2\theta-\frac{m^2}{\sin^2\theta}+A\right)S=0 .
\tag{5879}
```

```math
\frac{d}{d\rho}\!\left(\Delta\frac{dR}{d\rho}\right)+\left(\frac{K^2}{\Delta}-\lambda-\mu^2\rho^2\right)R=0,\qquad
\lambda=A+a^2x^2-2amx.
\tag{5880}
```

### The smooth equation

We again divide out the behaviour that we know, now with $k$ in the last factor. With $z=\rho-\rho_+$ and $d=\rho_+-\rho_-$:

```math
R=z^{-iK_+/d}\,(z+d)^{iK_-/d}\,e^{-ikz}\,y(z) .
\tag{5881}
```

```math
z(z+d)\,y''+\left[d-2iK_++(2-2ix-2ikd)z-2ikz^2\right]y'+\left[c_0+c_1z\right]y=0 .
\tag{5882}
```

```math
c_0=-\lambda-\mu^2\rho_+^2-ix-ikd+2K_+(x-k),\qquad c_1=2x(x-k)-\mu^2-2ik.
\tag{5883}
```

For $\mu=0$ this is (5867) with $s=0$. The method stays the same: Taylor series from the horizon outwards, then the split into the wave going
in, $C\,z^{q}$, and the wave going out. The energy flux far away is now proportional to $k$, so

```math
\Gamma=\frac{K_+}{k\,|C|^2}.
\tag{5884}
```

### The two pairs of equations

With $K=(\rho^2+a^2)x-am$ and $\Delta=\rho^2-\rho+a^2$, the radial pair is

```math
\sqrt\Delta\left(\frac{d}{d\rho}-\frac{iK}{\Delta}\right)P_-=(\lambda+i\mu\rho)P_+,\qquad
\sqrt\Delta\left(\frac{d}{d\rho}+\frac{iK}{\Delta}\right)P_+=(\lambda-i\mu\rho)P_- .
\tag{5886}
```

and the angular pair (Chandrasekhar and Page) is

```math
\begin{aligned}
\left(\frac{d}{d\theta}+\frac{\cot\theta}{2}-\frac{m}{\sin\theta}+ax\sin\theta\right)S_-&=(\lambda+a\mu\cos\theta)S_+,\\
\left(\frac{d}{d\theta}+\frac{\cot\theta}{2}+\frac{m}{\sin\theta}-ax\sin\theta\right)S_+&=-(\lambda-a\mu\cos\theta)S_-.
\end{aligned}
\tag{5887}
```

The mass now also sits in the angular pair. For every $j$ and $m$ there are two waves, one with $\lambda>0$ and one with $\lambda<0$. Without rotation
$\lambda=\pm(j+\tfrac12)$. Without mass both waves have the same $\Gamma$, and

```math
\lambda^2=\lambda_{(5860)}+1 .
\tag{5888}
```

### The eigenvalue $\lambda$

We expand $S_\pm$ in the known functions without rotation, for $j=|m|,|m|+1,\ldots$ Let $E$ be the diagonal matrix with $j+\tfrac12$, and $C_\pm$ the
matrix of $\cos\theta$ in (5862) for $s=\pm\tfrac12$. Because $\sin\theta$ comes from exchanging the derivative with $\cos\theta$, its matrix is $C_+E-EC_-$. So $\lambda$ is
an eigenvalue of one symmetric matrix:

```math
\begin{pmatrix}-a\mu\,C_+ & X\\ X^T & a\mu\,C_-\end{pmatrix},\qquad X=E+ax\,(C_+E-EC_-).
\tag{5889}
```

There is a good check, because for $a\mu=ax=c$ the eigenvalue is simple. I found this formula by trying numbers and did not prove it:

```math
\lambda=-\tfrac12\pm\sqrt{\left(j+\tfrac12\pm\tfrac12\right)^2-2mc+c^2}.
\tag{5890}
```

### The radial solver

The square roots disappear with $P_+=F$ and $P_-=\sqrt\Delta\,G$:

```math
\Delta F'=-iKF+\Delta(\lambda-i\mu\rho)G,\qquad
\Delta G'=\left(iK-\tfrac12\Delta'\right)G+(\lambda+i\mu\rho)F.
\tag{5891}
```

Far away we need only the part that goes in. If $q=G/F$ for the wave going in, then

```math
\Gamma=\frac{1-\Delta|q|^2}{\left|F-\Delta\,G\,q^*\right|^2} .
\tag{5892}
```

```math
q=\frac1\rho\left(c_0+\frac{c_1}{\rho}+\frac{c_2}{\rho^2}+\ldots\right),\qquad c_0=-\frac{\mu}{x+k}.
\tag{5893}
```

The precise solver goes another way. It uses one equation for the ratio $q=G/F$ alone:

```math
\Delta q'=\left(2iK-\tfrac12\Delta'\right)q+\lambda+i\mu\rho-\Delta(\lambda-i\mu\rho)q^2 .
\tag{5894}
```

### Spin 0 close to the threshold

Close to the threshold $k$ is much
smaller than $x$, and the split into two waves needed an enormous distance. The method above works much closer to the hole, so spin 0 now
uses it as well. With $v=R'/R$ for the wave going in, as a series in $1/\rho$:

```math
\Gamma=\frac{4K_+\,|\mathrm{Im}\,v|}{\Delta\left|R'-v^*R\right|^2}\qquad\text{for }|R|=1\text{ at the horizon.}
\tag{5895}
```

### The sums

For one spin state, with the angular velocity $\Omega$ and the temperature $\tau$ of the hole:

```math
Q=\sum_{\ell,m}\frac{\Gamma}{e^{(x-m\Omega)/\tau}-1}\;\;(\text{spin }0),\qquad
Q=\frac12\sum_{j,m,\pm}\frac{\Gamma}{e^{(x-m\Omega)/\tau}+1}\;\;(\text{spin }\tfrac12) .
\tag{5896}
```

and $J$ is the same sum with an extra factor $m$. The factor $\frac12$ is there because the two signs of $\lambda$ together stand for two spin states.

```math
f=\frac1{8\pi}\int_\mu^\infty x\,Q\,dx,\qquad g=\frac1{4\pi a_*}\int_\mu^\infty J\,dx.
\tag{5897}
```

### The shortcut

BlackHawk 3.0 does not solve the waves with mass. It takes the massless values and drops all energies below the mass:

```math
Q(x,\mu)\approx Q(x,0)\ \text{ for }x>\mu .
\tag{5898}
```

### All particles together

A hole of mass $M$ and rotation $a_*$ emits particle $i$ with $n_i$ spin states and $z_i=m_ic^2/kT_0(M)$. The totals are

```math
f=\sum_i n_i\,f_{s_i}(z_i,a_*),\qquad g=\sum_i n_i\,g_{s_i}(z_i,a_*).
\tag{5899}
```

The life of the hole follows from

```math
\frac{d\ln a_*}{d\ln M}=\frac gf-2,\qquad \frac{dM}{dt}=-f\,\frac{\hbar c^4}{G^2M^2}.
\tag{5900}
```

## Spin 1 with mass (W and Z)

### The even and the longitudinal wave

These two are coupled. In 2018 Frolov, Krtouš, Kubizňák and Santos found new variables that separate them, even around rotating holes. For a hole at rest:

```math
\frac{d}{d\rho}\!\left(\frac{\Delta}{q}\frac{dR}{d\rho}\right)
+\frac1q\left[\frac{x^2\rho^4}{\Delta}-L-\mu^2\rho^2-\frac{2\rho^2\nu x}{q}\right]R=0,\qquad q=1+\nu^2\rho^2,\quad\Delta=\rho^2-\rho .
\tag{5903}
```

The number $\nu$ solves $L\nu^2+x\nu-\mu^2=0$. Its two solutions are the two waves:

```math
\nu_{\rm even}=-\frac{x+\sqrt{x^2+4L\mu^2}}{2L},\qquad \nu_{\rm long}=\frac{2\mu^2}{x+\sqrt{x^2+4L\mu^2}} .
\tag{5904}
```

The odd wave fits in the same form with $q=\rho^2$ and without the last term. So one solver does all three, with $q=\alpha+\beta\rho^2$:

```math
\Delta R''+\Delta'R'-\frac{2\beta\rho}{q}\Delta R'+\left[\frac{x^2\rho^4}{\Delta}-L-\mu^2\rho^2-\frac{2\rho^2\nu x}{q}\right]R=0 .
\tag{5905}
```

### The transmission

The flux $(\Delta/q)\,\mathrm{Im}(R^*R')$ does not change with $\rho$. With $|R|=1$ at the horizon and $R\to C\,e^{-ik\rho}$ for the wave going in far away,
$k=\sqrt{x^2-\mu^2}$:

```math
\Gamma=\frac{x\,\beta}{(\alpha+\beta)\,k\,|C|^2}.
\tag{5906}
```

```math
\Gamma=\frac{4x}{\alpha+\beta}\,\frac{q\,|\mathrm{Im}\,v|}{\Delta\left|R'-v^*R\right|^2}.
\tag{5907}
```

### The wave going in

For $v=R'/R$, equation (5905) has the form $v'+v^2+b\,v+c=0$. We solve it for $v$ and repeat

```math
v\;\leftarrow\;-\frac b2-i\sqrt{c-\frac{b^2}4+v'} .
\tag{5910}
```

### The emission

For one of the three spin states, with the temperature $1/4\pi$ of a hole at rest:

```math
f=\frac1{24\pi}\int_\mu^\infty\frac{x}{e^{4\pi x}-1}\sum_\ell(2\ell+1)\left(\Gamma_{\rm odd}+\Gamma_{\rm even}+\Gamma_{\rm long}\right)dx .
\tag{5911}
```

### The equations

With $K=(\rho^2+a^2)x-am$, $\Delta=\rho^2-\rho+a^2$, $\sigma=x+a\nu^2(m-ax)$ and $q=1+\nu^2\rho^2$, the radial equation is

```math
\Delta R''+\Delta'R'-\frac{2\nu^2\rho}{q}\Delta R'+\left[\frac{K^2}{\Delta}-\Lambda-\mu^2\rho^2-\frac{2\rho^2\nu\sigma}{q}\right]R=0,\qquad
\Lambda=\frac{\mu^2}{\nu^2}-\frac\sigma\nu .
\tag{5913}
```

This is (5905) with rotation. The number $\nu$ now follows from the angular equation. With $u=\cos\theta$ and $q_\theta=1-\nu^2a^2u^2$, and $\nabla^2$ for the
angular part of the usual Laplace operator:

```math
q_\theta\left[\nabla^2+2amx-a^2x^2+a^2(x^2-\mu^2)u^2+\frac\sigma\nu+\frac{\mu^2}{\nu^2}\right]S
+2\nu^2a^2u(1-u^2)\frac{dS}{du}-\frac{2\sigma}\nu S=0 .
\tag{5914}
```

Expanded in spherical functions this is a matrix equation $M(\nu)\,v=0$. It is not a normal eigenvalue problem, because $\nu$ appears in many places. We
solve it with **Newton's method**, which needs a good first guess. The limit without mass gives one. With $\lambda$ from (5860) for spin $-1$:

```math
\nu\to\frac{\lambda\pm\sqrt{\lambda^2+4ax(m-ax)}}{2a(m-ax)}\;\;(\text{odd: }+,\ \text{even: }-),\qquad
\Lambda\to\lambda_{\rm spin\,0}\;\;(\text{long}).
\tag{5915}
```

For the odd wave $\nu$ becomes infinite at $m=ax$, and for the longitudinal wave it becomes very small. So we solve for numbers that stay moderate:

```math
\text{odd: }p=\nu a(m-ax),\qquad \text{even: }\nu,\qquad \text{long: }\Lambda .
\tag{5916}
```

The transmission is as in (5907), with the rotation in $K_+$. It is negative if the hole amplifies the wave:

```math
\Gamma=\frac{4K_+}{q(\rho_+)}\,\frac{q\,|\mathrm{Im}\,v|}{\Delta\left|R'-v^*R\right|^2}.
\tag{5917}
```

The sums, for one of the three spin states, are

```math
Q=\frac13\sum_{\ell,m}\frac{\Gamma_{\rm odd}+\Gamma_{\rm even}+\Gamma_{\rm long}}{e^{(x-m\Omega)/\tau}-1},\qquad J=\text{the same with an extra factor }m .
\tag{5918}
```

## Photons from decays

### Many pions

A photon of energy $E$ can only come from pions above a certain energy. From (5923):

```math
E_{\pi,\min}=E+\frac{m^2}{4E} .
\tag{5924}
```

We add the boxes of all pions, each weighted with the number of pions the hole emits:

```math
\frac{dN_\gamma}{dE\,dt}=\int_{E_{\pi,\min}}^\infty\frac{2}{p_\pi}\,\frac{dN_\pi}{dE_\pi\,dt}\,dE_\pi .
\tag{5925}
```

This is called **folding** one spectrum with another. The factor $1/p_\pi$ becomes infinite for a pion at rest, which is bad for numerical integration. The substitution
$E_\pi=m\cosh\eta$ removes it, because $dE_\pi=p_\pi\,d\eta$:

```math
\frac{dN_\gamma}{dE\,dt}=2\int_{\left|\ln(2E/m)\right|}^\infty\frac{dN_\pi}{dE_\pi\,dt}\bigg|_{E_\pi=m\cosh\eta}d\eta .
\tag{5926}
```

### Saving time

Folding needs the pion spectrum at many thousands of energies, and each one is a sum over waves. The spectrum is smooth, so we calculate it at 300 energies only and
draw a polynomial in $\eta$ through

```math
\ln\frac{dN_\pi}{dE_\pi\,dt}+\frac{E_\pi}{kT} .
\tag{5928}
```

### One formula for all decays

A particle of mass $m$ that decays in all directions equally gives photons with the spectrum $g(\varepsilon)$ when it is at rest. For any $g$
we get, with $E=m\cosh\eta$ for the particle:

```math
\frac{dN_\gamma}{dE\,dt}=\int g(\varepsilon)\,F\!\left(\left|\ln\frac E\varepsilon\right|\right)d\ln\varepsilon,\qquad
F(u)=\frac m2\int_u^\infty\frac{dN}{dE\,dt}\bigg|_{m\cosh\eta}d\eta .
\tag{5929}
```

### The muon

The spectrum is known from theory (Kuno and Okada 2001). With $y=2\varepsilon/m_\mu$ and $r=(m_e/m_\mu)^2$:

```math
g_\mu(\varepsilon)=\frac{2\alpha}{3\pi m_\mu y}\left[\left(3-5y+6y^2-6y^3+2y^4\right)\ln\frac{1-y}r+\frac{1-y}{12}\left(-102+46y-101y^2+55y^3\right)\right].
\tag{5930}
```

For soft photons we can check it ourselves. The electron's energy follows the known law $2x^2(3-2x)$ with $x=2E_e/m_\mu$, whose average of $\ln x$ is $-\frac5{12}$. With the
radiation of one sudden charge, $\frac\alpha\pi\left(\ln\frac{4E_e^2}{m_e^2}-2\right)$, this gives

```math
\varepsilon\,g_\mu\to\frac\alpha\pi\left(\ln\frac{m_\mu^2}{m_e^2}-\frac{17}6\right).
\tag{5931}
```

### The charged pion

In its rest frame the muon always has the same energy, $E_\mu=(m_\pi^2+m_\mu^2)/2m_\pi=109.8$ MeV, so a rapidity $\eta_\mu=\ln(m_\pi/m_\mu)$. Its photons are

```math
g_\pi(\varepsilon)=\int_{\varepsilon e^{-\eta_\mu}}^{\varepsilon e^{\eta_\mu}}\frac{g_\mu(\varepsilon')}{2\,\varepsilon'\sinh\eta_\mu}\,d\varepsilon' .
\tag{5932}
```

### The sudden charge

A particle gets the energy $E$ from the hole, gives $\omega$ to a photon and keeps $E'=E-\omega$, with momenta $p$ and $p'$. The heavy hole takes the recoil. For spin ½ this is the same problem as a nucleus that throws out an electron, solved by Knipp and Uhlenbeck in 1936. For spin 0 the last term is missing:

```math
\frac{dN}{d\omega}=\frac{\alpha}{\pi\omega}\frac{p'}{p}\left[S\,\ln\frac{E'+p'}m-2\right],\qquad
S=\frac{E^2+E'^2}{Ep'}\ \text{(spin ½)},\qquad S=\frac{2E'}{p'}\ \text{(spin 0)} .
\tag{5933}
```

### Fast particles

The formula of Coogan, Morrison and Profumo (2021), meant for fast particles, for comparison:

```math
\frac{dN}{d\omega}=\frac{\alpha}{2\pi E}P(x)\left[\ln\frac{4E^2(1-x)}{m^2}-1\right],\quad x=\frac\omega E,\quad
P=\frac{1+(1-x)^2}x\ \text{(spin ½)},\quad\frac{2(1-x)}x\ \text{(spin 0)}.
\tag{5934}
```

### How we use it

A quark carries colour, but the final particles have none. So we simulate a **pair** flying apart, each particle with energy $E$, and give half of the photons to each:

```math
\frac{dn_i}{d\ln E_\gamma}(E_\gamma;E)=\frac12\,\frac{\text{photons in the bin}}{\text{events}\times\text{width of the bin in }\ln E_\gamma} .
\tag{5937}
```

We do this for $u,d,s,c,b,t$, gluons, $\tau$, W, Z and Higgs, at energies from 1 to 1000 GeV.

The gluons are solved with their mass, with 8 colours and the odd and even waves of (5907) as the two directions of spin:

```math
\frac{d^2N_g}{dt\,dE}=\frac{8}{2\pi\hbar}\,\frac1{e^{4\pi x}-1}\sum_{\ell\ge1}(2\ell+1)\left[\Gamma_{\rm odd}(x,\mu,\ell)+\Gamma_{\rm even}(x,\mu,\ell)\right],\qquad E>m_gc^2 .
\tag{6036}
```

```math
\frac{dN_\gamma}{dE_\gamma\,dt}=\sum_i\int\frac{dN_i}{dE\,dt}\,\frac1{E_\gamma}\frac{dn_i}{d\ln E_\gamma}(E_\gamma;E)\,dE .
\tag{5938}
```

### The integral

PYTHIA was run at 16 energies $E_j$ only. Between them we draw a smooth curve (a cubic spline) through the number of photons in each bin. A spline depends linearly on the values it goes
through, so the integral over $E$ becomes a sum:

```math
\frac{dN_\gamma}{d\ln E_\gamma\,dt}=\sum_i\sum_jW_{ij}\,\frac{dn_i}{d\ln E_\gamma}(E_\gamma;E_j),\qquad W_{ij}=\int\frac{dN_i}{dE\,dt}\,\ell_j(\ln E)\,dE .
\tag{5939}
```

$\ell_j$ is the spline that is 1 at $E_j$ and 0 at all other $E_j$. The numbers $W_{ij}$ contain only the hole, and the table contains only PYTHIA. With $n_{ij}$ photons
counted in a bin and $N_{ij}$ pairs, the statistical error follows at once:

```math
\sigma^2=\sum_{ij}W_{ij}^2\,\frac{n_{ij}}{(2N_{ij}\,\Delta\ln E_\gamma)^2} .
\tag{5940}
```

## Spin 3/2, spin 2 with mass, the gluon, electric charge

### The factor for every spin

The factors in (5869) follow one rule, which also gives spin 3/2. With $K=\rho_+x-am$ and $d=\rho_+-\rho_-$:

```math
\Gamma=\frac{N_s\,d^{2s}}{|C|^2},\qquad
N_s=\frac{x^{2s-1}}{\prod_{n=-(s-1)}^{s-1}\left|K+\tfrac{i}{2}n\,d\right|},\qquad
N_{3/2}=\frac{x^2}{K^2+d^2/16}\quad(n=\pm\tfrac12).
\tag{5978}
```

### Spin 3/2: the equations

With a mass, the Rarita-Schwinger equation turns into three simple ones:

```math
(\gamma^b\nabla_b+\mu)\,\psi_a=0,\qquad \gamma^a\psi_a=0,\qquad \nabla^a\psi_a=0 .
\tag{5982}
```

A hole at rest has waves with $j=1/2,3/2,\dots$ and two parities. We put the parity into the sign of $\kappa=\pm(j+\tfrac12)$, as for the electron. For each $\kappa$ there are
two waves. A paper of 2026 separated them, even for rotating holes (arXiv:2611.16120). Every wave has a number $u$. For a hole at rest I found that the paper's
equation for it, of fourth degree, splits into

```math
(u-x)\,(u+x-\kappa\mu)=\tfrac34\,\mu^2(\kappa^2-1).
\tag{5983}
```

The solution near $u=x$ gives the wave we call **kind 3**, the other one **kind 1** (long). For $j=1/2$ only kind 1 exists. With $e=u-x$ the paper's radial equation contains

```math
A(\rho)=\mu^3\rho^3+2i\mu e\,\rho^2-2e\kappa\,\rho+\mu-i\kappa(\kappa^2-1) .
\tag{5984}
```

```math
A\Delta y''+(AB-\Delta A')\,y'+\left[A\,V+\Delta A''+(\Delta'-B+ix\Delta)A'\right]y=0 .
\tag{5985}
```

### The flux

To get $\Gamma$ we need the flux of $y$. I derived it from (5982) for holes at rest. With
$E=4x^2\rho^4+(\rho-\tfrac12)^2-\Delta(\mu^2\rho^2+\kappa^2)$:

```math
\Phi=\frac{\Delta^3}{E}\left[\frac{E^2}{|A|^2\Delta}\,|y'+Zy|^2-|y|^2\right],\qquad
Z=\frac{3}{2\Delta}+\frac3\rho-\frac{E'}{2E}-\frac{ix}{\rho-1}-i\left[\frac{x\rho^2}{\Delta}+\frac{2u\Delta-2x\rho^2(\mu^2\rho^2+\kappa^2)}{E}\right].
\tag{5986}
```

It does not change with $\rho$. At the horizon it is $H=(4x^2+\tfrac14)(4x^2+\tfrac94)/|A(1)|^2$. If $\Phi(y_1,y_2)$ is the same expression for two waves and $y_{\rm in}$
the wave going in far away, then

```math
\Gamma=\frac{H\,\Phi(y_{\rm in},y_{\rm in})}{|\Phi(y_{\rm in},y)|^2}.
\tag{5987}
```

The precise solver uses the amplitude $C$ of the wave going in instead, $y\to C\,\rho^{\,p}e^{-ik\rho}$ with $k=\sqrt{x^2-\mu^2}$:

```math
\Gamma=\frac{H\,(4x^2-\mu^2)}{\left[\left(\frac{x+k}{\mu}\right)^6-1\right]|C|^2}.
\tag{5988}
```

### The angular part

Around a rotating hole $j$ is no longer an exact label. Only $m$ is. The paper arXiv:2611.16120 found two operators that act on the four angular functions
$S_s$ ($s=\pm\tfrac32,\pm\tfrac12$) and that have common solutions. We expand each $S_s$ in the waves of the round sphere with fixed $j$. The operators then become
two real symmetric matrices, and this form is my own derivation:

```math
M_1=\mu\,T+x\,s^2-a\mu x\,\sin\theta\,J_x-a\mu^2\,s\cos\theta,
\qquad
M_2=-j(j+1)+a^2(x^2-\mu^2)\cos^2\theta+2ax\,s\cos\theta+2a\mu\,\sin\theta\,J_x .
\tag{5990}
```

Here $J_x$ is the ordinary $4\times4$ matrix of spin 3/2, and $T$ connects $s$ with $s+1$ at the same $j$:

```math
T_{s+1,s}=(J_x)_{s+1,s}\sqrt{(j-s)(j+s+1)},\qquad (J_x)_{s+1,s}=\tfrac{\sqrt3}2,\;1,\;\tfrac{\sqrt3}2 .
\tag{5991}
```

The matrices of $\cos\theta$ and $\sin\theta$ follow from the usual rules for adding angular momenta. Every common eigenvector is one wave:

```math
M_1S=\left(u+\tfrac54x\right)S,\qquad M_2S=\nu S .
\tag{5992}
```

The paper gives one equation between $u$ and $\nu$. In our units, with $z=\nu+\tfrac34-a^2x^2+2amx$ and $c=am-a^2x$, it reads

```math
16u^4-(16\mu^2+32x^2-40\mu^2z)u^2-32\mu^2\left[x(z-1)+3\mu^2c\right]u+9\mu^4z^2-8\mu^2x^2z-16\mu^2x^2+16x^4-36a^2\mu^6+96\mu^4xc=0 .
\tag{5993}
```

### The radial part

Equation (5985) stays the same. Its ingredients change. With $\Delta=\rho^2-\rho+a^2$, $K=x(\rho^2+a^2)-am$, $e=u-x$ and $\Lambda=\tfrac14-\nu+a^2x^2-2amx$
(without rotation $\Lambda=\kappa^2$):

```math
A=\mu^3\rho^3+2i\mu e\rho^2+\frac{3\mu^2(\Lambda-1)-4e(2x+e)}{2\mu}\,\rho+\mu+4i\mu c+\frac{i\left\{\mu^2\left[x(1-\Lambda)-4x-7u(1-\Lambda)+4u\right]-4e(u+x)^2\right\}}{3\mu^3} .
\tag{5994}
```

```math
B=5(\rho-\tfrac12)-2ix\rho+2iam,\qquad V=(x^2-\mu^2)\rho^2+(x^2-3ix)\rho-\tfrac52ix+4-\Lambda+a^2x^2-2amx .
\tag{5995}
```

```math
E=4K^2+(\rho-\tfrac12)^2-\Delta(\mu^2\rho^2+\Lambda),\qquad N=2u\Delta-2K(\mu^2\rho^2+\Lambda)+4a^2x-2am .
\tag{5996}
```

### Spin 2 with mass: the field

A graviton with a mass is described by a symmetric table $h_{ab}$ of ten functions with

```math
\nabla^c\nabla_c h_{ab}+2R_{acbd}h^{cd}=\mu^2h_{ab},\qquad \nabla^ah_{ab}=0,\qquad h^a{}_a=0 .
\tag{5998}
```

The conditions remove five. **Five** spin states remain, $0,\pm1,\pm2$, where the massless graviton has two. Extra dimensions would give such particles.

In October 2026 a paper separated these equations for rotating holes (arXiv:2610.40780). The plan is the same as in section 3: two matrices for the angles, one radial
equation, one flux. The matrices and the flux below are again my own derivation.

### Spin 2 with mass: the angular part

There are five functions $S_s$ with $s=\pm2,\pm1,0$. In the waves of the round sphere with fixed $\ell$ the two operators become

```math
M_1=\mu T+x\,s^2-a\mu x\sin\theta\,L_x+a\mu^2s\cos\theta,\qquad
M_2=-\ell(\ell+1)+a^2(x^2-\mu^2)\cos^2\theta-2ax\,s\cos\theta+2a\mu\sin\theta\,L_x ,
```

```math
T_{s+1,s}=(L_x)_{s+1,s}\sqrt{(\ell-s)(\ell+s+1)},\qquad (L_x)_{s+1,s}=1,\sqrt{\tfrac32},\sqrt{\tfrac32},1 .
\tag{5999}
```

$L_x$ is the ordinary $5\times5$ matrix of spin 2. Every common eigenvector is one wave:

```math
M_1S=U\,S,\qquad M_2S=\nu\,S .
\tag{6000}
```

The waves are numbered by falling $\nu$, for spin 3/2 too. Without rotation all waves of one $\ell$ have the same $\nu$ (for spin 2),

```math
a_*=0:\qquad\nu=-\ell(\ell+1),
\tag{6033}
```

and then they are numbered by rising $U$ (spin 3/2: rising $u$).

### Spin 2 with mass: the radial part

Equation (5985) stays, with $C=\Delta'-B+ix\Delta$ in front of $A'$ as before, and with

```math
B=6(\rho-\tfrac12)-2ix\rho+2iam,\qquad V=(x^2-\mu^2)\rho^2+(x^2-4ix)\rho-3ix+6+\nu .
\tag{6001}
```

$A=\sum A_n\rho^n$ is now of fourth degree. With $A_4=\mu^4$, $c=a^2x-am$ and $w_0=\nu+2+2amx-a^2x^2$ the others follow one after the other from

```math
\begin{aligned}
(5-n)\mu^2A_{n-1}=&-i\left[2xn(n-1)-6xn-2(U-4x)\right]A_n-(n+1)\left[n(n-3)+w_0\right]A_{n+1}\\
&-(n+2)(n+1)(1-n+2ic)A_{n+2}-a^2(n+3)(n+2)(n+1)A_{n+3},\qquad n=4,3,2,1,0 .
\end{aligned}
\tag{6002}
```

### Spin 2 with mass: the flux

I looked for all expressions of the right form that do not change with $\rho$. There is exactly one:

```math
\Phi=\frac{\Delta^4}{E}\left[\frac{E^2}{|A|^2\Delta^2}|y'+Zy|^2-|y|^2\right].
\tag{6003}
```

With $K=x(\rho^2+a^2)-am$ and $w=\mu^2\rho^2-\nu+a^2x^2-2amx$:

```math
E=8K^3+2K\Delta'^2+2U\Delta^2-4K\Delta w-4x\rho\Delta'\Delta  .
\tag{6004}
```

```math
N=\Delta w^2-4K^2w+4UK\Delta-2w\Delta+\mu^2\Delta(4\rho-2\rho^2-6a^2)+4K(x\rho-2x\rho^2+c-am)+12x\rho(c+am\rho) .
\tag{6005}
```

At the horizon the flux is $H=8K_+(4K_+^2+d^2)(K_+^2+d^2)/|A(\rho_+)|^2$. It has the sign of $K_+$. So waves with $x<m\Omega$ have negative $\Gamma$: they come back
**stronger**, as for every particle with whole-number spin. $\Gamma$ follows from (5987), and in the precise solver from

```math
\Gamma=\frac{4x(2x^2-\mu^2)\,H}{\left[\left(\frac{x+k}\mu\right)^8-1\right]|C|^2}.
\tag{6006}
```

### The gluon: 16 states

The strong force has 16 states at high energy. So **we use 16**, and show 24 only for comparison. For the two transverse waves:

```math
(Q,J)=\sum_{\ell,m}\frac{(1,m)\,(\Gamma_{\rm odd}+\Gamma_{\rm even})}{e^{(x-m\Omega)/T}-1},\qquad
f_{16}=16\cdot\frac1{16\pi}\int_\mu^\infty xQ\,dx,\qquad g_{16}=16\cdot\frac1{8\pi a_*}\int_\mu^\infty J\,dx .
\tag{6010}
```

### All particles with their mass

`gluon.py` holds this, with a table of $f$ and $g$ for rotating holes. The rule `"all"` in `evaporation.alpha`, `kerr_life.total_losses` and
`kerr_life.life` solves **every** particle with its mass:

```math
f_{\rm all}=f_{\rm full}-16\,f_{\rm shortcut}(z_g,a_*)+f_{16}(z_g,a_*),\qquad g_{\rm all}=\text{the same with }g,\qquad z_g=\frac{0.2\ {\rm GeV}}{kT_0}.
\tag{6011}
```

### Electric charge

Let the hole have the charge $Z$ and the particle the charge $c$, both in units of $e$. The strength of the electric force is $\alpha=1/137.036$, and

```math
q=\alpha\,c\,Z .
\tag{6012}
```

For $q>0$ the hole pushes the particle away. The charge is far too small to change the gravity of the hole. In the equations for spin 0 and spin 1/2 only $K$ changes:

```math
K=x(\rho^2+a^2)-am-q\rho .
\tag{6013}
```

At the horizon $\rho_+^2+a^2=\rho_+$ in our units, so the thermal factor contains simply $x-m\Omega-q$. For one spin state

```math
(N,E,J)=\frac1{2\pi}\int_\mu^\infty dx\sum_{\ell,m}\frac{(1,x,m)\,\Gamma}{e^{(x-m\Omega-q)/T}\pm1},\qquad f=\frac E4 .
\tag{6014}
```

### Which charge does the particle feel?

- **The charge afterwards**, $Z-c$. Page did this in 1977.
- **The mean**, $Z-\tfrac c2$. The energy of the hole's electric field changes by exactly this amount:

```math
\frac\alpha2\left[Z^2-(Z-c)^2\right]=\alpha\,c\left(Z-\frac c2\right).
\tag{6015}
```

### The charge of the hole

A hole with the charge $Z$ emits the charge $+c$ at a rate $N_c(Z)$ and $-c$ at a rate $N_{-c}(Z)$. After many particles the probability $P(Z)$ stays constant:

```math
\sum_c\left[P(Z+c)\,N_c(Z+c)-P(Z)\,N_c(Z)\right]=0,\qquad\text{sum over all particles and antiparticles.}
\tag{6016}
```

## The W with its charge

### The field equation

With $q=\alpha cZ$ from (6012), the electric potential is $q/\rho$. $D_\mu$ is the derivative that contains this potential, $W_{\mu\nu}=D_\mu W_\nu-D_\nu W_\mu$, and
$F_{\mu\nu}$ is the electric field:

```math
D_\mu W^{\mu\nu}-iF^{\mu\nu}W_\mu-\mu^2W^\nu=0 .
\tag{6018}
```

The middle term is the magnet. With exactly this strength the equation leads to a simple condition, the same as for the Z:

```math
D_\mu W^\mu=0 .
\tag{6019}
```

### Waves

For a hole at rest, with $f=1-1/\rho$, $L=\ell(\ell+1)$ and $\mathcal W=x-q/\rho$, the **even** waves have the form

```math
W_t=a\,Y,\qquad W_\rho=\frac bf\,Y,\qquad W_{\text{angle}}=c\;\partial Y,\qquad E=-\frac{i\mathcal W b}f-a'  .
\tag{6020}
```

all multiplied by $e^{-ixt}$. Equation (6018) then becomes four equations of first order:

```math
\begin{aligned}
a'&=-\frac{i\mathcal W}f\,b-E, &\qquad (\rho^2b)'&=L\,c-\frac{i\mathcal W\rho^2}f\,a,\\
c'&=\frac{G+b}f, & (\rho^2E)'&=-\frac Lf\,(i\mathcal Wc+a)-\frac{\mu^2\rho^2}f\,a+\frac{iq}f\,b,\\
L\,G&=\mu^2\rho^2b-i\mathcal W\rho^2E-iq\,a .
\end{aligned}
\tag{6021}
```

The fast solver uses $\alpha=\rho a$, $\beta=\rho b$, $\gamma=c$ instead. With $U=\mathcal W^2-f(\mu^2+L/\rho^2)$:

```math
\begin{aligned}
f^2\alpha_{\rho\rho}+U\alpha+\frac{i(2qf-\mathcal W)}{\rho^2}\beta&=0,\\
f^2\beta_{\rho\rho}+\Big(U-\frac{2f^2}{\rho^2}\Big)\beta+\frac{i(2qf-\mathcal W)}{\rho^2}\alpha+\frac{2Lf^2}{\rho^2}\gamma&=0,\\
f\,(f\gamma_\rho)_\rho+U\gamma+\frac{2f}{\rho^2}\beta&=0 .
\end{aligned}
\tag{6022}
```

### From the horizon to far away

With $\kappa=x-q$ there are two waves that go into the hole. Both begin with $(\rho-1)^{-i\kappa}$ times

```math
(a,b,c,E)=(0,\,0,\,1,\,L)\qquad\text{and}\qquad\Big(1,\,1,\,0,\,\frac{\mu^2+L-iq}{i\kappa}\Big).
\tag{6023}
```

Far away we need the waves that come in. We write them as $y'=Vy$ with a $3\times3$ matrix $V$, which obeys

```math
V'+V^2+PV+Q=0,\qquad V\approx-\frac{i\sqrt U}f  .
\tag{6024}
```

This current is the same at every $\rho$, for any two waves 1 and 2:

```math
J_{12}=\frac1{2i}\left[a_1^*\rho^2E_2+c_1^*LG_2-\rho^2E_1^*a_2-LG_1^*c_2\right].
\tag{6025}
```

Let $h$ be the matrix of $J$ for the two waves at the horizon, $n$ the one for the two incoming waves far away, and $T$ the mixed one. The sum of both transmissions is

```math
\Gamma_{\rm even}=\operatorname{tr}\left(T^{-1\dagger}\,h\,T^{-1}\,n\right),\qquad
h=-\begin{pmatrix}L\kappa&-iL\\ iL&(\mu^2+L)/\kappa\end{pmatrix}.
\tag{6026}
```

### Very small mass

Without mass, a charged wave of spin 1 has two states that obey a Teukolsky equation, also with rotation:

```math
\frac1\Delta\frac{d}{d\rho}\Big(\Delta^2\frac{dR}{d\rho}\Big)+\Big[\frac{K^2-i\Delta'K}{\Delta}+4ix\rho-2iq-\lambda\Big]R=0,\qquad K=x(\rho^2+a^2)-am-q\rho .
\tag{6027}
```

The third state becomes a charged wave of spin 0. So for $\mu\to0$

```math
\Gamma_{\rm odd}\to\Gamma_{(6027)},\qquad \Gamma_{\rm even}\to\Gamma_{(6027)}+\Gamma_{\text{spin 0}}  .
\tag{6028}
```

### Rotating hole: an approximation

With mass, charge and rotation together the equations do not separate, as far as I know. So we use a rule, wave by wave:

```math
\Gamma_W(a_*,q)\approx\Gamma_W(a_*,0)\cdot\frac{\Gamma_W(0,q)}{\Gamma_W(0,0)}\cdot\frac{\Gamma_0(a_*,q)/\Gamma_0(a_*,0)}{\Gamma_0(0,q)/\Gamma_0(0,0)} .
\tag{6029}
```
