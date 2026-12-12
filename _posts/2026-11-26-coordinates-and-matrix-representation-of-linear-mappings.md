---
title: "Linear Algebra - Coordinates and Matrix Representation of Linear Mappings"
date: 2026-11-26
categories: [Prerequisite Mathematics, Linear Algebra]
tags: [mathematics, linear-algebra]
math: true
---

## Motivation

수학에는 여러 종류의 vector space가 존재한다.
우리에게 가장 친숙한 Euclidean space ($\mathbb{R}^n$)부터 polynomial space, matrix space, 그리고 function space까지.

Coordinate mapping은 polynomial 등의 abstract vector를 우리에게 친숙한 Euclidean vector $(x_1,\ldots,x_n)$로 변환하여 다룰 수 있게 해준다.

또한 coordinate mapping에 더해 matrix representation을 활용하면 abstract vector space 간의 linear mapping을 matrix와 vector의 multiplication으로 다룰 수 있다.

이 포스트는 coordinate mapping과 matrix representation을 다룬다.

## Coordinate Mapping

어떤 $n$-dimensional vector space $V$와 그것의 ordered basis $B=(\mathbf{v}_1,\ldots,{\mathbf{v}_n})$을 생각해보자. $B$는 basis이므로 $V$ 내의 **모든** vector $\mathbf{x}$를 **유일하게** linear combination으로 나타낼 수 있다. 수식으로 나타내면,

$$
\forall \mathbf{x} \in V \quad
\exists! \lambda_1,\ldots,\lambda_n \in \mathbb{R}: \quad
\mathbf{x} = \sum_{i=1}^n \lambda_i \mathbf{v}_i
$$

위 명제가 성립하는 이유는
1. $B$는 $V$를 generate하므로, $V$ 내의 모든 vector는 $B$의 linear combination이고,
2. $B$는 linearly independent하므로, 그 linear combination은 unique하기 때문이다.

즉, vector space의 모든 vector는 basis의 linear combination으로 표현할 수 있으며, 그 linear combination의 coefficient들은 유일하게 결정된다.

이때 그 linear combination의 coefficient들을 (대응되는 basis vector의 순서대로) Euclidean vector의 element로 나열한 것이 coordinate이다.

$B = \set{\mathbf{v}_1,\ldots,\mathbf{v}_n}$을 basis로 갖는 $n$-dimensional vector space $V$의 각 vector $\mathbf{x}$를 그것의 coordinate로 대응하는 linear mapping을 coordinate mapping이라 하고, 다음과 같이 정의한다.

$$
\begin{align}
    \phi_B : V &\to \mathbb{R}^n \\
    \mathbf{x} &\mapsto \phi_B(\mathbf{x}) =
    \begin{bmatrix}
        \lambda_1 \\
        \vdots    \\
        \lambda_n
    \end{bmatrix}
    \quad \text{where} \quad \mathbf{x} = \sum_{i=1}^n \lambda_i \mathbf{v}_i
\end{align}
$$

이때 $V$와 $\mathbb{R}^n$ 모두 $n$-dimensional vector space이므로 둘은 서로 isomorphic하며 $\phi_B$는 isomorphism mapping이다.

주의할 점은 임의의 vector space의 각 vector는 어떤 basis를 기준삼는지에 따라 서로 다른 coordinate을 가질 수 있다.

## Matrix Representation of Linear Mapping

Abstract vector를 coordinate로써의 Euclidean vector로 바꿨듯이, abstract vector 간 linear mapping 또한 matrix로 변환할 수 있으며 이를 matrix representation of linear mapping이라 한다.

어떤 vector space $V$와 $W$가 각각 ordered basis $B = (\mathbf{v_1},\ldots,\mathbf{v}_n)$와 $C = (\mathbf{w_1},\ldots,\mathbf{w_m})$를 갖는다고 하자. Matrix representation of $T$, $A$가 다음의 성질을 만족한다면, linear mapping을 matrix multiplication으로써 수행할 수 있을 것이다.

$$
\forall \mathbf{x} \in V: \quad
\phi_C(T(\mathbf{x})) = A \phi_B(\mathbf{x})
$$

모든 $\mathbf{x}$에 대해 $T(\mathbf{x})$는 $W$의 vector이며, 따라서 $T(\mathbf{x})$는 $W$의 basis, $C = \set{\mathbf{w_1},\ldots,\mathbf{w_m}}$의 linear combination으로 유일하게 표현할 수 있다.

이때 일반성을 잃지 않고, $V$에 속한 각 $\mathbf{x}$를 $B$의 unique linear combination으로 표현한다.

$$
\mathbf{x} =
\lambda_1\mathbf{v}_1 + \cdots + \lambda_n\mathbf{v}_n
$$

$T$의 linearity를 활용하면 다음을 얻을 수 있다.

$$
\begin{align}
    T(\mathbf{x}) &=
    T(\lambda_1\mathbf{v}_1 + \cdots + \lambda_n\mathbf{v}_n) \\ &=
    \lambda_1T(\mathbf{v}_1) + \cdots + \lambda_nT(\mathbf{v}_n)
\end{align}
$$

이때 $j \in \set{1,\ldots,n}$에 대해 각 $T{(\mathbf{v}_j)}$는 $W$의 basis $C = \set{\mathbf{w}_1,\ldots,\mathbf{w}_m}$의 unique linear combination으로 나타낼 수 있다. 그 linear combination의 각 $\mathbf{w}_i$에 대응되는 coefficient를 $a_{ij}$라고 하자.

$$
T(\mathbf{v}_j) = a_{1j}\mathbf{w}_1 + \cdots + a_{mj}\mathbf{w}_m
$$

각 coefficient $a_{ij}$를 row $i$, column $j$의 element로 갖는 $m \times n$ matrix $A$는 우리가 처음에 원한 성질을 만족한다.

$$
\begin{align}
    \phi_C(T(\mathbf{x})) &=
    \phi_C(
        T(\sum_{j=1}^n \lambda_j \mathbf{v}_j)
    ) \\ &=
    \phi_C(
        \sum_{j=1}^n \lambda_j (\sum_{i=1}^m a_{ij}\mathbf{w}_i)
    ) \\ &=
    \phi_C(
        (\sum_{j=1}^n \lambda_j a_{1j})\mathbf{w}_1 +
        \cdots +
        (\sum_{j=1}^n \lambda_j a_{mj})\mathbf{w}_m
    ) \\ &=
    \begin{bmatrix}
        \sum_{j=1}^n \lambda_j a_{1j} &
        \cdots &
        \sum_{j=1}^n \lambda_j a_{mj}
    \end{bmatrix}^T \\ &=
    \begin{bmatrix}
        a_{11} & \cdots & a_{1n} \\
        \vdots & \ddots & \vdots \\
        a_{m1} & \cdots & a_{mn}
    \end{bmatrix}
    \begin{bmatrix}
        \lambda_1 \\
        \vdots \\
        \lambda_n
    \end{bmatrix} \\ &=
    A\phi_B(\mathbf{x})
\end{align}
$$

이처럼 basis $B$와 $C$에 대해 linear mapping $T$를 matrix로 표현하는 matrix를 **matrix representation of** $T$ **with respect to the ordered basis** $B$ **of** $V$ **and the ordered basis** $C$ **of** $W$라고 하며, $\Phi_{C\leftarrow B}(T)$ 혹은 $[T]_{C\leftarrow B}$와 같이 표기한다.

다시금 정리하자면,

$$
\Phi_{C\leftarrow B}(T) = 
\begin{bmatrix}
|&&|\\
[T(\mathbf v_1)]_C&
\cdots&
[T(\mathbf v_n)]_C\\
|&&|
\end{bmatrix}
$$

이며, representation matrix의 column $j$는 $T(\mathbf{v}_j)$를 basis $C$에 대해 표현한 coordinate vector이다.
