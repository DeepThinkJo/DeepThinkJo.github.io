---
title: "Linear Algebra - Basis Change"
date: 2026-11-27
categories: [Prerequisite Mathematics, Linear Algebra]
tags: [mathematics, linear-algebra]
math: true
---

## Motivation

Basis change는 내가 linear algebra를 공부하며 가장 헷갈리는 내용이었다.
이번 기회에 완벽하게 정리하기 위해 이 내용을 포스팅한다.

Basis change의 목적은 다음과 같다.

직관적으로, 어떤 polynomial을 polynomial space의 basis의 linear combination으로 표현한다고 생각해보자.

Standard basis $E=(1,x,x^2,\ldots)$로 표현하는 것이 non-standard basis $B=(3,3.14x,2.718x^2-1.414x, \ldots)$로 표현하는 것보다 훨씬 수월하지 않겠는가?

물론 당면한 문제에 따라 non-standard basis를 기준삼는 게 더 바람직한 상황이 생길 수도 있다. 따라서 어떤 basis로 표현된 vector의 coordinate을 다른 basis에 대한 coordinate으로 바꿔 표현하는 방법이 필요하다.

그것이 바로 basis change이다.

내가 헷갈렸던 이유는, Euclidean space $\mathbb{R}^n$과 다른 abstract vector space가 서로 basis change matrix를 구하는 방법이 다르기 때문이다.

이 포스트에서는 각각 자세히, 완벽하게 설명하겠다.

## Basis Recap

Linear algebra에서 배우는 vector space와 관련된 개념들은 가장 중요한 결론 중 하나를 도출한다.
바로 vector space 내의 모든 vector는 basis의 linear combination으로 나타낼 수 있으며 그것은 유일하다는 것이다.
식으로 표현하면, 어떤 $n$-dimensional vector space $V$와 그것의 ordered basis $B=(\mathbf{b}_1,\ldots,\mathbf{b}_n)$에 대해,

$$
\forall \mathbf{x} \in V \exists! \lambda_1, \ldots, \lambda_n \in \mathbb{R} : \mathbf{x} = \lambda_1\mathbf{b}_1 + \cdots \lambda_n\mathbf{b}_n
$$

이 명제는 이후 전개할 내용에 매우 필수적이다.

## Basis Change in Euclidean Space

Euclidean space와 abstract vector space를 구분지어 설명하는 이유는 Euclidean space가 가진 특수성 때문이다. 아래에서 자세히 설명하겠다.

Euclidean space $\mathbb{R}^n$의 standard basis는 다음과 같다.

$$
E =
(\mathbf{e}_1,\mathbf{e}_2,\ldots,\mathbf{e}_n) =
(
    \begin{bmatrix}
        1 \\ 0 \\ \vdots \\ 0
    \end{bmatrix},
    \begin{bmatrix}
        0 \\ 1 \\ \vdots \\ 0
    \end{bmatrix},
    \ldots,
    \begin{bmatrix}
        0 \\ 0 \\ \vdots \\ 1
    \end{bmatrix}
)  
$$

어떤 vector $\mathbf{x}=(x_1,\ldots,x_n) \in \mathbf{R}^n$를 $E$의 linear combination으로 표현하면 다음과 같다.

$$
\begin{bmatrix}
    x_1 \\ x_2 \\ \vdots \\ x_n
\end{bmatrix}
=
x_1
\begin{bmatrix}
    1 \\ 0 \\ \vdots \\ 0
\end{bmatrix}
+
x_2
\begin{bmatrix}
    0 \\ 1 \\ \vdots \\ 0
\end{bmatrix}
+ \cdots +
x_n
\begin{bmatrix}
    0 \\ 0 \\ \vdots \\ 1
\end{bmatrix}
$$

따라서 다음이 성립한다.

$$
\forall \mathbf{x} \in \mathbb{R}^n: \mathbf{x} = [\mathbf{x}]_E
$$

즉, $\mathbb{R}^n$ 내의 모든 vector는 standard basis에 대한 그것의 coordinate 그 자체이다.

일반적인, 또는 다른 abstract vector space는 위 성질을 갖지 않기 때문에 이처럼 경우를 나누어 설명하는 것이다.

