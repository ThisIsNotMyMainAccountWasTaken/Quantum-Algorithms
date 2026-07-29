import matplotlib.pyplot as plt
from qiskit_aer.primitives import SamplerV2 as Sampler
from circuit import create_quantum_circuit, build_simulation_circuit, GiveKeys

#build a circuit for a certain time

def CircuitTime(Time, Steps, sim_circuit, mass, hopping_parameter, gauge_coupling, N):

    # Time evolution
    sim_circuit = build_simulation_circuit(
        Time,
        Steps,
        sim_circuit,
        mass,
        hopping_parameter,
        gauge_coupling,
        N
    )

    sim_circuit.measure_all()

    sampler = Sampler()
    job = sampler.run([sim_circuit], shots=1024)
    result = job.result()
    pub_result = result[0]
    counts = pub_result.join_data().get_counts()

    clean_counts = {k.replace(" ", ""): v for k, v in counts.items()}

    target_keys = GiveKeys(N)

    frequency = sum(
        clean_counts.get(key, 0)
        for key in target_keys
    )

    print(f"Time: {Time:.2f}")
    print(f"Target States: {target_keys}")
    print(f"Frequency: {frequency}")
    print("-" * 40)

    return Time, frequency

N = 10

# Defining constants
mass = 0.2
hoppping_parameter = 1.0
gauge_coupling = 0.5

# Run Params
Range = 2
Substeps = 10

times_list = []
frequencies_list = []

for i in range(Range * Substeps + 1):

    Time = i / Substeps
    Steps = max(1, i)      # Better than a fixed 4

    t, freq = CircuitTime(
        Time,
        Steps,
        create_quantum_circuit(N),
        mass,
        hoppping_parameter,
        gauge_coupling,
        N
    )

    times_list.append(t)
    frequencies_list.append(freq / 1024)

# Plot
plt.figure(figsize=(10,6))
plt.bar(
    times_list,
    frequencies_list,
    color='b',
    edgecolor='black',
    label=f"State: Resonance",
    width = 0.02
)

plt.xlabel("Time (t)")
plt.ylabel("Occurrence Frequency (out of 2048 shots)")
plt.title("Meson Collision: Resonance Key-State Frequency vs Time")
plt.grid(True)
plt.legend()
plt.savefig("result.png", dpi=300, bbox_inches='tight')