"""
Industrial Environmental Noise Cancellation
==========================================

This module implements a real-time feed-forward industrial ANC system using
Filtered-X LMS. The code is structured for clarity and future extension to
multiple channels (multi-reference / multi-error setups).
"""

import queue
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import sounddevice as sd


# =========================
# Configuration parameters
# =========================

@dataclass
class ANCConfig:
    """Configuration parameters for the ANC controller."""

    # Audio interface configuration
    sample_rate: int = 48_000  # Sampling frequency in Hz (industrial noise often < 1 kHz)
    block_size: int = 256  # Samples per audio callback. Lower => lower latency.
    dtype: str = "float32"  # Data type for audio samples

    # Channel mapping (adjust to match the audio interface routing)
    reference_input_channel: int = 0  # Index of reference microphone input
    error_input_channel: int = 1  # Index of error microphone input
    speaker_output_channel: int = 0  # Index of loudspeaker output channel
    num_input_channels: int = 2  # Total number of input channels opened from interface
    num_output_channels: int = 1  # Total number of output channels opened from interface

    # Adaptive filter configuration
    filter_length: int = 128  # Number of taps for the adaptive control filter
    step_size: float = 0.0005  # LMS adaptation step size (mu)
    leakage: float = 0.0  # Optional leakage factor (0 = no leakage)

    # Secondary path estimate (speaker -> error microphone transfer)
    # This should be measured offline if possible. Here we assume a simple FIR.
    secondary_path_estimate: List[float] = field(
        default_factory=lambda: [0.0] * 15
    )
    secondary_path_delay: int = 8  # Delay (in samples) applied in the estimate

    # Output scaling to prevent clipping
    output_gain: float = 0.5

    # Diagnostics / logging
    status_interval: float = 1.0  # Seconds between status printouts

    # Device indices (set to None to use system default)
    input_device: Optional[int] = None
    output_device: Optional[int] = None


class FxLMSController:
    """Single-channel Filtered-X LMS adaptive controller."""

    def __init__(self, config: ANCConfig):
        self.config = config
        self.filter_length = config.filter_length
        self.step_size = config.step_size
        self.leakage = config.leakage

        # Adaptive control filter coefficients (initialized to zero)
        self.weights = np.zeros(self.filter_length, dtype=np.float32)

        # Buffers to store the latest reference samples and their filtered versions
        self.reference_buffer = np.zeros(self.filter_length, dtype=np.float32)
        self.filtered_reference_buffer = np.zeros(
            self.filter_length, dtype=np.float32
        )

        # Secondary path estimate: simple FIR with optional pure delay
        self.secondary_path = self._build_secondary_path_estimate(config)
        self.secondary_buffer = np.zeros(len(self.secondary_path), dtype=np.float32)

        # Small constant to prevent division by zero in normalization
        self.eps = 1e-8

    def _build_secondary_path_estimate(self, config: ANCConfig) -> np.ndarray:
        """Construct the estimated secondary path impulse response."""

        sec = np.asarray(config.secondary_path_estimate, dtype=np.float32)
        if np.allclose(sec, 0.0):
            # Provide a default crude estimate: unit impulse with delay
            sec = np.zeros(config.secondary_path_delay + 1, dtype=np.float32)
            sec[-1] = 1.0
        else:
            # Optionally pad with delay samples
            if config.secondary_path_delay > 0:
                sec = np.concatenate(
                    [np.zeros(config.secondary_path_delay, dtype=np.float32), sec]
                )
        return sec

    def process_block(self, reference: np.ndarray, error: np.ndarray) -> np.ndarray:
        """
        Process a block of reference and error signals.

        Parameters
        ----------
        reference: np.ndarray
            Block of reference microphone samples (1-D, length = block_size).
        error: np.ndarray
            Block of error microphone samples (used for weight adaptation).

        Returns
        -------
        np.ndarray
            Block of anti-noise samples to send to the loudspeaker.
        """

        block_size = reference.shape[0]
        output = np.zeros(block_size, dtype=np.float32)

        for n in range(block_size):
            ref_sample = reference[n]
            err_sample = error[n]

            # Update the rolling buffers (newest sample at index 0)
            self.reference_buffer[1:] = self.reference_buffer[:-1]
            self.reference_buffer[0] = ref_sample

            # Filter the reference through the secondary path estimate
            self.secondary_buffer[1:] = self.secondary_buffer[:-1]
            self.secondary_buffer[0] = ref_sample
            filtered_sample = np.dot(self.secondary_path, self.secondary_buffer)

            self.filtered_reference_buffer[1:] = self.filtered_reference_buffer[:-1]
            self.filtered_reference_buffer[0] = filtered_sample

            # Generate controller output (anti-noise) via convolution
            anti_noise = np.dot(self.weights, self.reference_buffer)
            output[n] = anti_noise

            # Normalized LMS weight update (Filtered-X LMS)
            norm_factor = np.dot(
                self.filtered_reference_buffer, self.filtered_reference_buffer
            )
            mu_norm = self.step_size / (norm_factor + self.eps)

            # Apply optional leakage (weight decay) to maintain stability
            if self.leakage != 0.0:
                self.weights *= (1.0 - self.leakage)

            self.weights += 2.0 * mu_norm * err_sample * self.filtered_reference_buffer

        return output


class StatusMonitor(threading.Thread):
    """Thread printing diagnostic statistics from the audio callback."""

    def __init__(self, stats_queue: "queue.Queue[float]", interval: float = 1.0):
        super().__init__(daemon=True)
        self.stats_queue = stats_queue
        self.interval = interval
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                # Consume all RMS values available during the interval
                rms_values = []
                while True:
                    rms = self.stats_queue.get_nowait()
                    rms_values.append(rms)
            except queue.Empty:
                pass

            if rms_values:
                avg_rms = np.mean(rms_values)
                print(
                    f"[ANC] Error microphone RMS: {avg_rms:.6f} "
                    f"({20 * np.log10(max(avg_rms, 1e-12)):.1f} dBFS)"
                )

            self._stop_event.wait(self.interval)


class IndustrialANCSystem:
    """High-level orchestration of the ANC system."""

    def __init__(self, config: ANCConfig):
        self.config = config
        self.controller = FxLMSController(config)
        # NOTE: To scale to multiple channels (e.g., several reference/error
        # microphone pairs), create additional FxLMSController instances and
        # iterate over them in the callback, routing each reference/error pair
        # to its respective loudspeaker output. The surrounding infrastructure
        # (queues, monitors) already supports such extensions.
        self.stats_queue: "queue.Queue[float]" = queue.Queue()
        self.status_monitor = StatusMonitor(
            self.stats_queue, interval=config.status_interval
        )

        # Set to True when a shutdown is requested (from signal handler or exception)
        self._should_stop = threading.Event()

    def _audio_callback(self, indata, outdata, frames, time_info, status):
        """Audio callback executed by sounddevice in the realtime thread."""

        if status:
            print(f"[ANC] Audio callback status: {status}")

        try:
            # Extract reference and error signals from the input buffer
            reference = indata[:, self.config.reference_input_channel].copy()
            error = indata[:, self.config.error_input_channel].copy()

            # Run the adaptive controller
            anti_noise = self.controller.process_block(reference, error)
            anti_noise *= self.config.output_gain

            # Place the anti-noise into the appropriate output channel
            outdata[:] = 0.0
            outdata[:, self.config.speaker_output_channel] = anti_noise

            # Push RMS statistics to the monitor thread
            rms = float(np.sqrt(np.mean(np.square(error))))
            self.stats_queue.put_nowait(rms)
        except Exception as exc:  # noqa: BLE001 - we must avoid crashing the callback
            print(f"[ANC] Exception in audio callback: {exc}")
            outdata[:] = 0.0

    def start(self) -> None:
        """Start the ANC system."""

        print("[ANC] Starting industrial active noise control system...")
        print(
            "[ANC] Press Ctrl+C to stop. Ensure microphones and speakers "
            "are properly connected."
        )

        self.status_monitor.start()

        stream = sd.Stream(
            samplerate=self.config.sample_rate,
            blocksize=self.config.block_size,
            dtype=self.config.dtype,
            channels=(self.config.num_input_channels, self.config.num_output_channels),
            callback=self._audio_callback,
            latency="low",
            device=(self.config.input_device, self.config.output_device),
        )

        with stream:
            while not self._should_stop.is_set():
                time.sleep(0.1)

        print("[ANC] ANC system stopped.")

    def stop(self) -> None:
        """Signal the controller to stop."""

        self._should_stop.set()
        self.status_monitor.stop()
        self.status_monitor.join(timeout=1.0)


# =====================
# Helper functionality
# =====================

def graceful_shutdown_handler(anc_system: IndustrialANCSystem):
    """Create a signal handler to stop the ANC system cleanly."""

    def handler(signum, frame):  # noqa: ANN001 - signature dictated by signal module
        print(f"\n[ANC] Received signal {signum}. Shutting down...")
        anc_system.stop()

    return handler


def configure_secondary_path(config: ANCConfig) -> None:
    """Placeholder for secondary path calibration logic.

    In a production system we would measure the secondary path by emitting
    broadband noise through the loudspeaker and recording the resulting
    response at the error microphone. The impulse response can then be
    estimated (e.g., via least squares) and stored here.

    For this reference implementation we simply build a delayed unit impulse
    which captures the dominant delay of the loudspeaker-to-microphone path.
    Engineers can replace this function with an actual measurement routine.
    """

    config.secondary_path_estimate = [0.0] * (config.secondary_path_delay + 1)
    config.secondary_path_estimate[-1] = 1.0


# ========================
# Entry point / main logic
# ========================

def main() -> None:
    """Entry point for the industrial ANC program."""

    config = ANCConfig()

    # Optional: update the secondary path estimate using a calibration routine
    configure_secondary_path(config)

    anc_system = IndustrialANCSystem(config)

    # Register signal handlers for clean shutdown on SIGINT / SIGTERM
    signal.signal(signal.SIGINT, graceful_shutdown_handler(anc_system))
    signal.signal(signal.SIGTERM, graceful_shutdown_handler(anc_system))

    try:
        anc_system.start()
    except KeyboardInterrupt:
        print("\n[ANC] Keyboard interrupt received. Stopping...")
    finally:
        anc_system.stop()


if __name__ == "__main__":
    main()
