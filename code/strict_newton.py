"""Multinomial Newton-Cholesky only, with objective-preserving conditioning.
No L-BFGS fallback. Orthonormal class contrasts remove the softmax gauge;
feature centering/scaling is internal and the original L2 penalty is retained.
Diagonal damping stabilizes Newton steps, without changing the objective.
"""

import time
import numpy as np
from scipy.linalg import helmert, cho_factor, cho_solve, LinAlgError
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression


class VerifiedNewton(LogisticRegression):
    def fit(self, X, y, sample_weight=None):
        if sample_weight is not None:
            raise ValueError("Only unweighted common-pixel training is configured")
        started = time.perf_counter()
        X = np.asarray(X, float)
        self.classes_, target = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)
        q = k - 1
        p = d + 1
        B = helmert(k, full=False).T
        mu = X.mean(0)
        s = np.maximum(X.std(0), 1e-8)
        Z = np.column_stack(((X - mu) / s, np.ones(n)))
        reg = np.r_[1 / (self.C * n * s * s), 0.0]
        A = np.zeros((q, p))
        damped = 0
        history = []

        def state(a, need=True):
            logits = (Z @ a.T) @ B.T
            loss = float(
                np.mean(logsumexp(logits, axis=1) - logits[np.arange(n), target])
                + 0.5 * np.sum(a * a * reg)
            )
            if not need:
                return loss
            P = softmax(logits, axis=1)
            res = P.copy()
            res[np.arange(n), target] -= 1
            G = (res @ B).T @ Z / n + a * reg
            W = (B @ a[:, :d]) / s
            gradient = res.T @ X / n + W / (self.C * n)
            original = float(max(np.abs(gradient).max(), np.abs(res.mean(0)).max()))
            return loss, P, G, original

        for iteration in range(int(self.max_iter) + 1):
            loss, P, G, original = state(A)
            scaled = float(np.abs(G).max())
            if original <= self.tol and scaled <= self.tol:
                break
            if iteration == self.max_iter:
                raise RuntimeError(
                    f"Newton-Cholesky did not converge: K={d}, C={self.C}, original={original}, scaled={scaled}"
                )
            PB = P @ B
            H = np.empty((q * p, q * p))
            for a in range(q):
                for b in range(a + 1):
                    cov = P @ (B[:, a] * B[:, b]) - PB[:, a] * PB[:, b]
                    block = Z.T @ (Z * cov[:, None]) / n
                    if a == b:
                        block.flat[:: p + 1] += reg
                    H[a * p : (a + 1) * p, b * p : (b + 1) * p] = block
                    if a != b:
                        H[b * p : (b + 1) * p, a * p : (a + 1) * p] = block.T
            H = (H + H.T) * 0.5
            g = G.ravel()
            damping = 0.0
            direction = None
            for attempt in range(16):
                try:
                    h = H.copy()
                    if damping:
                        h.flat[:: len(h) + 1] += damping
                    direction = cho_solve(
                        cho_factor(h, lower=True, check_finite=False),
                        g,
                        check_finite=False,
                    )
                    descent = float(g @ direction)
                    if not np.isfinite(direction).all() or descent <= 0:
                        raise LinAlgError("Non-descent Newton direction")
                    alpha = 1.0
                    accepted = False
                    for backtrack in range(55):
                        candidate = A - alpha * direction.reshape(q, p)
                        newloss = state(candidate, False)
                        if (
                            np.isfinite(newloss)
                            and newloss < loss
                            and newloss <= loss - 1e-4 * alpha * descent
                        ):
                            accepted = True
                            break
                        if np.isfinite(newloss) and abs(newloss - loss) <= 8 * np.finfo(
                            float
                        ).eps * max(1.0, abs(loss)):
                            nl, _, ng, no = state(candidate)
                            if max(no, float(np.abs(ng).max())) < max(original, scaled):
                                accepted = True
                                break
                        alpha *= 0.5
                    if not accepted:
                        raise LinAlgError("Line search requires a stabilized step")
                    A = candidate
                    break
                except LinAlgError:
                    damping = (
                        max(1e-12, max(float(np.diag(H).max()), 1e-6) * 1e-12)
                        if damping == 0
                        else damping * 10
                    )
            else:
                raise RuntimeError(
                    f"Newton-Cholesky factorization/line search failed at K={d}"
                )
            damped += int(damping > 0)
            history.append(
                dict(
                    iteration=iteration + 1,
                    loss=loss,
                    gradient=original,
                    scaled_gradient=scaled,
                    damping=damping,
                    step=alpha,
                )
            )
        self.coef_ = (B @ A[:, :d]) / s
        self.intercept_ = B @ A[:, d] - self.coef_ @ mu
        self.n_features_in_ = d
        self.n_iter_ = np.array([iteration], dtype=np.int32)
        res = self.predict_proba(X)
        res[np.arange(n), target] -= 1
        independent = float(
            max(
                np.abs(res.T @ X / n + self.coef_ / (self.C * n)).max(),
                np.abs(res.mean(0)).max(),
            )
        )
        if not np.isfinite(independent) or independent > 1.05 * self.tol:
            raise RuntimeError(f"Independent convergence check failed: {independent}")
        self.newton_diagnostics_ = dict(
            solver="newton-cholesky",
            implementation="Exact multinomial objective in orthonormal class contrasts; original-unit L2 preserved; damped Cholesky steps only",
            channels=d,
            C=self.C,
            tol=self.tol,
            iterations=iteration,
            gradient_inf_norm=independent,
            scaled_gradient_inf_norm=scaled,
            objective=loss,
            converged=True,
            numerical_revision="roundoff-gradient-progress-v2",
            damped_steps=damped,
            fallback=False,
            seconds=time.perf_counter() - started,
        )
        return self


def fit_record(model, X, y, records):
    model.fit(X, y)
    records.append(dict(model.newton_diagnostics_))
