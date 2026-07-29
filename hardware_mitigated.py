import matplotlib.pyplot as plt
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as HardwareSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from circuit import create_quantum_circuit, build_simulation_circuit, GiveKeys

N = 10
mass = 0.2
hoppping_parameter = 1.0
gauge_coupling = 0.5
HW_SHOTS = 1024

# M3 readout mitigation + ZNE for gate/decoherence errors

import mthree
import numpy as np

NOISE_FACTORS = (1, 3, 5)  # circuit-folding scale factors for ZNE


def fold_global(qc, scale_factor):
    """
    Amplify circuit noise by inserting (scale_factor - 1) / 2 extra
    (inverse, forward) passes: C -> C (C_dagger C)^n. Logically identical
    to the original circuit, but exposes it to more gate noise.
    """
    if scale_factor == 1:
        return qc.copy()
    if (scale_factor - 1) % 2 != 0:
        raise ValueError("scale_factor must be odd (1, 3, 5, ...)")
    folded = qc.copy()
    n_pairs = (scale_factor - 1) // 2
    for _ in range(n_pairs):
        folded = folded.compose(qc.inverse())
        folded = folded.compose(qc)
    return folded


def build_hardware_circuit_unmeasured(Time, Steps, mass, hopping_parameter, gauge_coupling, N):
    """Same physics circuit as before, but WITHOUT measurement -- folding needs a unitary circuit."""
    qc = create_quantum_circuit(N)
    qc = build_simulation_circuit(Time, Steps, qc, mass, hopping_parameter, gauge_coupling, N)
    return qc


def run_hardware_sweep_mitigated(times_i_range, substeps, N, mass, hopping_parameter,
                                  gauge_coupling, backend_name=None):
    service = QiskitRuntimeService()
    backend = service.backend(backend_name) if backend_name else service.least_busy(operational=True, simulator=False)
    print(f"Running on: {backend.name}")

    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    target_keys = GiveKeys(N)
    all_qubits = list(range(N))

    # One-time M3 calibration for the qubits we'll measure -- reused for every circuit below
    mit = mthree.M3Mitigation(backend)
    mit.cals_from_system(all_qubits, shots=8192)

    times_list, raw_frequencies, zne_frequencies = [], [], []

    for i in times_i_range:
        Time = i / substeps
        Steps = max(1, i)
        base_qc = build_hardware_circuit_unmeasured(Time, Steps, mass, hopping_parameter, gauge_coupling, N)

        scale_metrics = []
        for scale in NOISE_FACTORS:
            folded = fold_global(base_qc, scale)
            folded.measure_all()
            isa_circuit = pm.run(folded)

            sampler = HardwareSampler(mode=backend)
            job = sampler.run([isa_circuit], shots=HW_SHOTS)
            counts = job.result()[0].data.meas.get_counts()
            clean_counts = {k.replace(" ", ""): v for k, v in counts.items()}

            # M3: correct readout errors before computing the metric
            quasi_probs = mit.apply_correction(clean_counts, all_qubits)
            metric = sum(quasi_probs.get(key, 0.0) for key in target_keys)
            scale_metrics.append(metric)

        raw_frequencies.append(scale_metrics[0])  # unmitigated-for-gate-noise baseline

        # ZNE: fit metric vs noise scale, extrapolate to scale = 0
        slope, intercept = np.polyfit(NOISE_FACTORS, scale_metrics, deg=1)
        zne_frequencies.append(intercept)

        times_list.append(Time)
        print(f"t={Time:.2f}  raw(1x)={scale_metrics[0]:.3f}  ZNE={intercept:.3f}")

    return times_list, raw_frequencies, zne_frequencies


# Cost warning below applies -- start small
HW_RANGE = 2
HW_SUBSTEPS = 5  # only 11 time points x 3 noise scales = 33 circuits total

hw_times, hw_raw, hw_zne = run_hardware_sweep_mitigated(
    range(HW_RANGE * HW_SUBSTEPS + 1),
    HW_SUBSTEPS,
    N,
    mass,
    hoppping_parameter,
    gauge_coupling,
)

plt.figure(figsize=(10, 6))
plt.bar([t - 0.01 for t in hw_times], hw_raw, width=0.02, color='gray', edgecolor='black', label="Raw (M3 only)")
plt.bar([t + 0.01 for t in hw_times], hw_zne, width=0.02, color='r', edgecolor='black', label="M3 + ZNE corrected")
plt.xlabel("Time (t)")
plt.ylabel(f"Occurrence Frequency (out of {HW_SHOTS} shots)")
plt.title("Meson Collision: Resonance Key-State Frequency vs Time (mitigated)")
plt.grid(True)
plt.legend()
plt.show()