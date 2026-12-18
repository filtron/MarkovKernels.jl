"""
    backward_operator(h, k::AbstractMarkovKernel)

Computes the output of the backward operator associated with k, gvien the input h, i.e.

```math
∫ h(y) k(y, x) dy
```
"""
function backward_operator(h, k::AbstractMarkovKernel) end

backward_operator(k1::AbstractMarkovKernel, k2::AbstractMarkovKernel) =
    forward_operator(k2, k1)

backward_operator(::FlatLikelihood, k::AbstractMarkovKernel) = FlatLikelihood()
backward_operator(::Likelihood{<:AbstractMarkovKernel,<:Missing}, k::AbstractMarkovKernel) =
    backward_operator(FlatLikelihood(), k)

# apparently needed to break ambiguity 
backward_operator(::Likelihood{<:StochasticMatrix,<:Missing}, k::StochasticMatrix) =
    backward_operator(FlatLikelihood(), k)

function backward_operator(h::Likelihood{<:StochasticMatrix}, k::StochasticMatrix)
    P = probability_matrix(k)
    hout = similar(h, axes(P, 2))
    return backward_operator!(hout, h, k)
end

backward_operator!(
    hout::LikelihoodVector,
    ::Likelihood{<:AbstractMarkovKernel,<:Missing},
    k::StochasticMatrix,
) = backward_operator!(hout, FlatLikelihood(), k)

function backward_operator!(hout::LikelihoodVector, ::FlatLikelihood, k::StochasticMatrix)
    ls = likelihood_vector(hout)
    P = probability_matrix(k)
    sum!(ls, adjoint(P))
    return hout
end

function backward_operator!(
    hout::LikelihoodVector,
    h::Likelihood{<:StochasticMatrix},
    k::StochasticMatrix,
)
    hk = measurement_model(h)
    hy = measurement(h)
    P = probability_matrix(hk)
    ls = view(P, hy, :)
    h = LikelihoodVector(ls)
    return backward_operator!(hout, h, k)
end

function backward_operator(h::LikelihoodVector, k::StochasticMatrix)
    P = probability_matrix(k)
    hout = similar(h, axes(P, 2))
    hout = backward_operator!(hout, h, k)
    return hout
end

function backward_operator!(
    hout::LikelihoodVector,
    h::LikelihoodVector,
    k::StochasticMatrix,
)
    lsout = likelihood_vector(hout)
    ls = likelihood_vector(h)
    P = probability_matrix(k)
    lsout = mul!(lsout, adjoint(P), ls)
    return hout
end

function backward_operator(h::LogQuadraticLikelihood, k::AffineHomoskedasticNormalKernel)
    Φ = slope(mean(k))
    Q = covparam(k)
    Tout = promote_type(
        eltype(h.y),
        eltype(h.C),
        eltype(Φ),
        eltype(intercept(mean(k))),
        eltype(Q),
    )
    yout = h.y isa Number ? zero(Tout) : similar(h.y, Tout)
    Cout = if h.C isa Number
        zero(Tout)
    elseif h.C isa Adjoint
        similar(parent(h.C), Tout, size(Φ, 2))'
    else
        similar(h.C, Tout, size(h.C, 1), size(Φ, 2))
    end
    hout = LogQuadraticLikelihood(zero(h.logconst), yout, Cout)
    return backward_operator!(hout, h, k)
end

function backward_operator_work(
    h::LogQuadraticLikelihood,
    k::AffineHomoskedasticNormalKernel,
)
    C = observation_matrix(h)
    C isa Number && return nothing
    T = promote_type(eltype(C), eltype(slope(mean(k))), eltype(covparam(k)))
    return similar(C, T, sum(size(C)), size(C, 1))
end

function backward_operator!(
    hout::LogQuadraticLikelihood,
    h::LogQuadraticLikelihood,
    k::AffineHomoskedasticNormalKernel,
    work_arr = backward_operator_work(h, k),
)
    μ, Q = mean(k), covparam(k)
    Φ, u = slope(μ), intercept(μ)
    C = observation_matrix(h)
    y = observation(h)
    T = eltype(y)

    Rhat = C isa Number ? stein(Q, C, I) : stein(Q, C, I, work_arr)
    L = lsqrt(Rhat)

    if y isa AbstractArray && y !== observation(hout) && C !== observation_matrix(hout)
        copyto!(observation(hout), y)
        mul!(observation(hout), C, u, -one(T), one(T))
        ldiv!(L, observation(hout))

        mul!(observation_matrix(hout), C, Φ)
        ldiv!(L, observation_matrix(hout))
    else
        hout.y = L \ (y - C * u)
        hout.C = L \ (C * Φ)
    end

    hout.logconst =
        convert(typeof(hout.logconst), logconstant(h) - _nscale(T) * 2 * logdet(L))
    return hout
end

backward_operator!(
    hout::LogQuadraticLikelihood,
    h::Likelihood{<:AffineHomoskedasticNormalKernel},
    k::AffineHomoskedasticNormalKernel,
) = backward_operator!(hout, LogQuadraticLikelihood(h), k)

backward_operator!(
    hout::LogQuadraticLikelihood,
    h::Likelihood{<:AffineHomoskedasticNormalKernel},
    k::AffineHomoskedasticNormalKernel,
    work_arr,
) = backward_operator!(hout, LogQuadraticLikelihood(h), k, work_arr)

backward_operator(
    h::Likelihood{<:AffineHomoskedasticNormalKernel},
    k::AffineHomoskedasticNormalKernel,
) = backward_operator(LogQuadraticLikelihood(h), k)

function backward_operator(
    h::Likelihood{<:AffineDiracKernel},
    k::AffineHomoskedasticNormalKernel,
)
    μ, Q = mean(k), covparam(k)
    Φ, u = slope(μ), intercept(μ)

    kh = h.K
    yh = h.y
    C = slope(mean(kh))
    yhout = yh - intercept(mean(kh))

    Rhat = stein(Q, C)

    Khout = NormalKernel(compose(mean(kh), mean(k)), Rhat)
    hout = Likelihood(Khout, yhout) # maybe return LogQuadraticLikelihood for consistency?

    return hout
end
