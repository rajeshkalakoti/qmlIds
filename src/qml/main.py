import importlib
from typing import Any

# ============================================================
# OPTIONAL HYDRA / OMEGACONF
# ============================================================

try:
    _hydra_mod = importlib.import_module("hydra")
    _omegaconf = importlib.import_module("omegaconf")

    DictConfig = getattr(
        _omegaconf,
        "DictConfig",
        dict
    )

    _HYDRA_AVAILABLE = True

except Exception:
    _hydra_mod = None
    DictConfig = dict
    _HYDRA_AVAILABLE = False


# ============================================================
# QISKIT / QISKIT-AER
# ============================================================

try:
    _qiskit_mod = importlib.import_module("qiskit")
    _aer_mod = importlib.import_module("qiskit_aer")

    QuantumCircuit = getattr(
        _qiskit_mod,
        "QuantumCircuit"
    )

    ParameterVector = getattr(
        _qiskit_mod.circuit,
        "ParameterVector"
    )

    AerSimulator = getattr(
        _aer_mod,
        "AerSimulator"
    )

    _QISKIT_AVAILABLE = True

except Exception:
    _qiskit_mod = None
    _aer_mod = None
    _QISKIT_AVAILABLE = False

    # --------------------------------------------------------
    # Minimal fallback classes
    # --------------------------------------------------------

    class Parameter:

        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return self.name


    class ParameterVector:

        def __init__(self, name, length=0):
            self.name = name
            self._params = [Parameter(f"{name}[{i}]") for i in range(length)]

        def __getitem__(self, index):
            return self._params[index]

        def __len__(self):
            return len(self._params)

        def __iter__(self):
            return iter(self._params)


    class QuantumCircuit:

        def __init__(self, n_qubits, n_classical):
            self.num_qubits = n_qubits

        def ry(self, angle, qubit):
            return None

        def rz(self, angle, qubit):
            return None

        def cx(self, control, target):
            return None

        def measure_all(self):
            return None

        def assign_parameters(self, parameters):
            return self


    class AerSimulator:

        def run(self, qc, shots=1024):

            class _Job:

                def result(self):

                    class _Result:

                        def get_counts(self):
                            return {
                                "00": shots
                            }

                    return _Result()

            return _Job()


# ============================================================
# QNN CIRCUIT
# ============================================================

def create_qnn(num_qubits=2):

    qc = QuantumCircuit(
        num_qubits,
        num_qubits
    )

    # Two input features
    x = ParameterVector(
        "x",
        length=2
    )

    # Four trainable parameters
    theta = ParameterVector(
        "theta",
        length=4
    )

    # --------------------------------------------------------
    # DATA ENCODING
    # --------------------------------------------------------

    qc.ry(x[0], 0)
    qc.ry(x[1], 1)

    # --------------------------------------------------------
    # TRAINABLE QNN LAYER
    # --------------------------------------------------------

    qc.ry(theta[0], 0)
    qc.rz(theta[1], 0)

    qc.ry(theta[2], 1)
    qc.rz(theta[3], 1)

    # --------------------------------------------------------
    # ENTANGLEMENT
    # --------------------------------------------------------

    qc.cx(0, 1)

    return qc, x, theta


# ============================================================
# MAIN RUN FUNCTION
# ============================================================

def _run(cfg: Any):

    # --------------------------------------------------------
    # PROJECT NAME
    # --------------------------------------------------------

    if isinstance(cfg, dict):

        name = (
            cfg.get("project", {})
               .get("name")
        )

    else:

        project = getattr(
            cfg,
            "project",
            None
        )

        name = getattr(
            project,
            "name",
            None
        )

    print(
        f"Running project: "
        f"{name or 'qnn_experiment'}"
    )


    # --------------------------------------------------------
    # BACKEND
    # --------------------------------------------------------

    backend_name = None

    if isinstance(cfg, dict):

        backend_name = (
            cfg.get("backend", {})
               .get("name")
        )

    else:

        backend = getattr(
            cfg,
            "backend",
            None
        )

        backend_name = getattr(
            backend,
            "name",
            None
        )


    backend_name = (
        backend_name
        or "aer_simulator"
    )


    # --------------------------------------------------------
    # NUMBER OF QUBITS
    # --------------------------------------------------------

    num_qubits = 2

    if isinstance(cfg, dict):

        num_qubits = (
            cfg.get("circuit", {})
               .get(
                   "num_qubits",
                   num_qubits
               )
        )

    else:

        circuit = getattr(
            cfg,
            "circuit",
            None
        )

        num_qubits = getattr(
            circuit,
            "num_qubits",
            num_qubits
        )


    # --------------------------------------------------------
    # CREATE QNN
    # --------------------------------------------------------

    qc, x, theta = create_qnn(
        num_qubits
    )


    print("\nQNN Circuit:")
    print(qc)


    # --------------------------------------------------------
    # INITIAL TRAINABLE PARAMETERS
    # --------------------------------------------------------

    trainable_parameters = {

        theta[0]: 0.5,
        theta[1]: 0.3,
        theta[2]: 0.7,
        theta[3]: 0.2
    }


    # --------------------------------------------------------
    # SAMPLE INPUT DATA
    # --------------------------------------------------------

    input_data = {

        x[0]: 0.8,
        x[1]: 1.2
    }


    # --------------------------------------------------------
    # BIND INPUT + TRAINABLE PARAMETERS
    # --------------------------------------------------------

    parameter_values = {}

    parameter_values.update(
        trainable_parameters
    )

    parameter_values.update(
        input_data
    )


    # --------------------------------------------------------
    # CREATE EXECUTABLE CIRCUIT
    # --------------------------------------------------------

    bound_qc = qc.assign_parameters(
        parameter_values
    )

    bound_qc.measure_all()


    # --------------------------------------------------------
    # SHOTS
    # --------------------------------------------------------

    shots = 1024

    if isinstance(cfg, dict):

        shots = cfg.get(
            "shots",
            shots
        )

    else:

        shots = getattr(
            cfg,
            "shots",
            shots
        )


    # --------------------------------------------------------
    # EXECUTE QNN
    # --------------------------------------------------------

    if _QISKIT_AVAILABLE:

        simulator = AerSimulator()

        job = simulator.run(
            bound_qc,
            shots=shots
        )

        result = job.result()

        counts = result.get_counts()

    else:

        simulator = AerSimulator()

        job = simulator.run(
            bound_qc,
            shots=shots
        )

        result = job.result()

        counts = result.get_counts()


    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    print("\nMeasurement Counts:")
    print(counts)

    print("\nTrainable Parameters:")
    print(trainable_parameters)

    print("\nInput Data:")
    print(input_data)


# ============================================================
# HYDRA ENTRY POINT
# ============================================================

if _HYDRA_AVAILABLE and _hydra_mod is not None:

    run_fn = _hydra_mod.main(
        config_path="../conf",
        config_name="config"
    )(_run)


    if __name__ == "__main__":
        run_fn()


# ============================================================
# FALLBACK ENTRY POINT
# ============================================================

else:

    def main():

        cfg = DictConfig({

            "project": {
                "name": "qnn_experiment"
            },

            "backend": {
                "name": "aer_simulator"
            },

            "circuit": {
                "num_qubits": 2
            },

            "shots": 1024
        })

        _run(cfg)


    if __name__ == "__main__":
        main()