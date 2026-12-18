@safetestset "backward_operator" begin
    using MarkovKernels, LinearAlgebra

    n, m = 2, 3
    etys = (Float64,)

    @testset "backward_operator | StochasticMatrix / LikelihoodVector" begin
        for T in etys
            π = exp.(randn(T, m))
            π = π / sum(π)

            C0 = ProbabilityVector(π)

            Pxx = exp.(randn(T, m, m))
            Pxx = Pxx * Diagonal(1 ./ [sum(p) for p in eachcol(Pxx)])
            Kxx = StochasticMatrix(Pxx)

            Pyx = exp.(randn(T, n, m))
            Pyx = Pyx * Diagonal(1 ./ [sum(p) for p in eachcol(Pyx)])
            Kyx = StochasticMatrix(Pyx)
            y = rand(1:n)

            L = Likelihood(Kyx, y)

            # forward / backward
            C1, Bxx = invert(C0, Kxx)
            C1, ll_fb = posterior_and_loglike(C1, L)
            C0_fb, Fxx_fb = invert(C1, Bxx)

            # backward / forward
            L0 = backward_operator(L, Kxx)
            C0_bf, ll_bf = posterior_and_loglike(C0, L0)

            @test ll_fb ≈ ll_bf

            L2 = FlatLikelihood()
            @test backward_operator(Kxx, Kyx) ≈ forward_operator(Kyx, Kxx)
            @test backward_operator(L2, Kxx) ==
                  L2 ==
                  backward_operator(Likelihood(Kxx, missing), Kxx)

            h = LikelihoodVector(ones(T, m))
            hout = similar(h)
            @test backward_operator!(hout, FlatLikelihood(), Kxx) ≈
                  backward_operator(h, Kxx)
            @test backward_operator!(hout, FlatLikelihood(), Kxx) ≈
                  backward_operator!(similar(hout), FlatLikelihood(), Kxx)
        end
    end

    @testset "backward_operator | Multivariate NormalKernel" begin
        n, m = 2, 3
        etys = (Float64, ComplexF64)
        for T in etys
            Φ = LinearMap(randn(T, m, m))
            Σ = Cholesky(UpperTriangular(ones(T, m, m)))
            K = NormalKernel(Φ, Σ)
            x0 = randn(T, m)
            x = rand(condition(K, x0))

            C1 = LinearMap(randn(n, m))
            R1 = Cholesky(UpperTriangular(ones(n, n)))
            K1 = NormalKernel(C1, R1)
            y1 = rand(condition(K1, x))
            L1 = Likelihood(K1, y1)

            C2 = LinearMap(adjoint(randn(m)))
            R2 = exp(randn(real(T)))
            K2 = NormalKernel(C2, R2)
            y2 = rand(condition(K2, x))
            L2 = Likelihood(K2, y2)

            R3 = exp(randn(real(T))) * I
            K3 = NormalKernel(C1, I)
            y3 = rand(condition(K3, x))
            L3 = Likelihood(K3, y3)

            K4 = DiracKernel(C1)
            y4 = rand(condition(K4, x))
            L4 = Likelihood(K4, y4)

            K5 = DiracKernel(C2)
            y5 = rand(condition(K5, x))
            L5 = Likelihood(K5, y5)

            Ls = (L1, L2, L3, L4, L5)
            for L in Ls
                N = condition(K, x0)
                NCgt, llgt = posterior_and_loglike(N, L)

                Lnew = backward_operator(L, K)
                ll = log(Lnew, x0)

                @test ll ≈ llgt

                if L.K isa AffineHomoskedasticNormalKernel && L.y isa AbstractArray
                    Lq = LogQuadraticLikelihood(L)
                    Lqexpected = backward_operator(Lq, K)
                    hout = LogQuadraticLikelihood(
                        zero(Lqexpected.logconst),
                        similar(Lqexpected.y),
                        similar(Lqexpected.C),
                    )
                    ybuf, Cbuf = hout.y, hout.C
                    @test backward_operator!(hout, Lq, K) === hout
                    @test hout.y === ybuf
                    @test hout.C === Cbuf
                    @test hout.logconst ≈ Lqexpected.logconst
                    @test hout.y ≈ Lqexpected.y
                    @test hout.C ≈ Lqexpected.C
                end
            end

            L = FlatLikelihood()
            @test L == backward_operator(L, K)
        end
    end

    @testset "backward_operator | Univariate NormalKernel" begin
        etys = (Float64, ComplexF64)
        for T in etys
            Φ = LinearMap(randn(T))
            Σ = exp(randn(real(T)))
            K = NormalKernel(Φ, Σ)
            x0 = randn(T)
            x = rand(condition(K, x0))

            C1 = LinearMap(randn(T))
            R1 = exp(randn(real(T)))
            K1 = NormalKernel(C1, R1)
            y1 = rand(condition(K1, x))
            L1 = Likelihood(K1, y1)

            R2 = exp(randn(real(T))) * I
            K2 = NormalKernel(C1, R2)
            y2 = rand(condition(K2, x))
            L2 = Likelihood(K2, y2)

            Ls = (L1, L2)
            for L in Ls
                N = condition(K, x0)
                NCgt, llgt = posterior_and_loglike(N, L)

                Lnew = backward_operator(L, K)
                ll = log(Lnew, x0)

                @test ll ≈ llgt
            end

            L = FlatLikelihood()
            @test L == backward_operator(L, K)
        end
    end
end
