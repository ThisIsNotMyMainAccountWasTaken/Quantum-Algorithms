import matplotlib.pyplot as plt
from circuit_utils import create_quantum_circuit, build_simulation_circuit, GiveKeys

N = 10
mass = 0.2
hoppping_parameter = 1.0
gauge_coupling = 0.5

# Running the sweep on real IBM quantum hardware

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as HardwareSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# One-time setup (only needs to run once per machine, then it's cached):
QiskitRuntimeService.save_account(
    channel="ibm_quantum_platform",
    token="gy2cZXat_YHc5zHy6RNRDXNDEgUjm_wJ1mjSeJd0wx1f",
    overwrite=True,
)

HW_SHOTS = 1024  # single source of truth, matches the simulator run above

def build_hardware_circuit(Time, Steps, mass, hopping_parameter, gauge_coupling, N):
    """Build one Trotterized circuit with measurement, ready for transpilation."""
    qc = create_quantum_circuit(N)
    qc = build_simulation_circuit(Time, Steps, qc, mass, hopping_parameter, gauge_coupling, N)
    qc.measure_all()
    return qc


def run_hardware_sweep(times_i_range, substeps, N, mass, hopping_parameter, gauge_coupling):
    """
    Transpiles and submits every circuit in the sweep as a single batched job
    on the least-busy real IBM backend, then returns (times, frequencies).
    """
    service = QiskitRuntimeService()
    backend = service.least_busy(operational=True, simulator=False)
    print(f"Running on: {backend.name}")

    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)

    times_list = []
    isa_circuits = []

    for i in times_i_range:
        Time = i / substeps
        Steps = max(1, i)
        qc = build_hardware_circuit(Time, Steps, mass, hopping_parameter, gauge_coupling, N)
        isa_circuits.append(pm.run(qc))
        times_list.append(Time)

    sampler = HardwareSampler(mode=backend)
    job = sampler.run(isa_circuits, shots=HW_SHOTS)
    print(f"Job ID: {job.job_id()} — submitted {len(isa_circuits)} circuits")

    result = job.result()
    target_keys = GiveKeys(N)
    frequencies_list = []

    for pub_result in result:
        counts = pub_result.data.meas.get_counts()
        clean_counts = {k.replace(" ", ""): v for k, v in counts.items()}
        freq = sum(clean_counts.get(key, 0) for key in target_keys)
        frequencies_list.append(freq / HW_SHOTS)

    return times_list, frequencies_list


# Hardware runs are slow/costly — use a coarser sweep than the simulator pass.
HW_RANGE = 2
HW_SUBSTEPS = 10  # ~21 circuits in one job, vs 101 on the simulator

hw_times, hw_frequencies = run_hardware_sweep(
    range(HW_RANGE * HW_SUBSTEPS + 1),
    HW_SUBSTEPS,
    N,
    mass,
    hoppping_parameter,
    gauge_coupling,
)

plt.figure(figsize=(10, 6))
plt.bar(
    hw_times,
    hw_frequencies,
    color='r',
    edgecolor='black',
    label="State: Resonance (real hardware)",
    width=0.05,
)
plt.xlabel("Time (t)")
plt.ylabel(f"Occurrence Frequency (out of {HW_SHOTS} shots)")
plt.title(f"Meson Collision: Resonance Key-State Frequency vs Time ({'/'.join([])}real hardware)")
plt.grid(True)
plt.legend()
plt.show()