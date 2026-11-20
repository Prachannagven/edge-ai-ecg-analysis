// Streaming, fixed-point QRS energy detector and heart-rate estimator.
//
// Input contract: signed, uniformly sampled ECG. The detector uses a
// first-difference energy envelope; provide a band-limited ECG (roughly
// 5--20 Hz) for best results. sample_valid may be sparse, but each asserted
// sample_valid represents exactly one sample at SAMPLE_RATE_HZ.
module qrs_heart_rate #(
    parameter int SAMPLE_RATE_HZ       = 500,
    parameter int SAMPLE_WIDTH         = 16,
    parameter int INTEGRATION_MS       = 150,
    parameter int REFRACTORY_MS        = 200,
    parameter int MIN_RR_MS            = 300,
    parameter int MAX_RR_MS            = 2000,
    parameter int MAX_BPM              = 240,
    parameter int MIN_BPM              = 30
) (
    input  logic                           clk,
    input  logic                           rst,
    input  logic                           sample_valid,
    input  logic signed [SAMPLE_WIDTH-1:0] sample_in,

    output logic                           qrs_valid,
    output logic [31:0]                    qrs_sample_interval,
    output logic                           heart_rate_valid,
    output logic [15:0]                    heart_rate_bpm
);
    localparam int WINDOW_SAMPLES_RAW = (SAMPLE_RATE_HZ * INTEGRATION_MS + 999) / 1000;
    localparam int WINDOW_SAMPLES = (WINDOW_SAMPLES_RAW < 1) ? 1 : WINDOW_SAMPLES_RAW;
    localparam int WINDOW_PTR_W = (WINDOW_SAMPLES <= 1) ? 1 : $clog2(WINDOW_SAMPLES);
    localparam int WINDOW_COUNT_W = (WINDOW_SAMPLES <= 1) ? 1 : $clog2(WINDOW_SAMPLES + 1);
    localparam int ENERGY_W = 2 * SAMPLE_WIDTH + 2;
    localparam int INTEGRAL_W = ENERGY_W + WINDOW_COUNT_W;
    localparam int REFRAC_SAMPLES = (SAMPLE_RATE_HZ * REFRACTORY_MS + 999) / 1000;
    localparam int MIN_RR_SAMPLES = (SAMPLE_RATE_HZ * MIN_RR_MS + 999) / 1000;
    localparam int MAX_RR_SAMPLES = (SAMPLE_RATE_HZ * MAX_RR_MS) / 1000;

    logic signed [SAMPLE_WIDTH-1:0] previous_sample;
    logic [ENERGY_W-1:0] energy_window [0:WINDOW_SAMPLES-1];
    logic [WINDOW_PTR_W-1:0] window_ptr;
    logic [WINDOW_COUNT_W-1:0] window_count;
    logic [INTEGRAL_W-1:0] integrated_energy;
    logic [INTEGRAL_W-1:0] integrated_next;
    logic [ENERGY_W-1:0] old_energy;

    logic [SAMPLE_WIDTH:0] derivative_abs;
    logic signed [SAMPLE_WIDTH:0] derivative;
    logic [ENERGY_W-1:0] derivative_abs_ext;
    logic [ENERGY_W-1:0] derivative_energy;
    logic [INTEGRAL_W-1:0] signal_level;
    logic [INTEGRAL_W-1:0] noise_level;
    logic [INTEGRAL_W-1:0] detection_threshold;
    logic [INTEGRAL_W-1:0] candidate_peak;
    logic in_candidate;
    logic baseline_initialized;
    logic [31:0] refractory_count;
    logic [31:0] samples_since_qrs;
    logic have_previous_qrs;

    // Sequential restoring divider for BPM = 60 * sample_rate / RR samples.
    logic divider_busy;
    logic [5:0] divider_step;
    logic [31:0] dividend;
    logic [31:0] quotient;
    logic [32:0] remainder;
    logic [31:0] divisor;
    logic [32:0] remainder_shifted;
    logic [31:0] quotient_next;
    logic [32:0] remainder_next;

    integer i;

    always_comb begin
        derivative = {sample_in[SAMPLE_WIDTH-1], sample_in} -
                     {previous_sample[SAMPLE_WIDTH-1], previous_sample};
        if (derivative[SAMPLE_WIDTH])
            derivative_abs = -derivative;
        else
            derivative_abs = derivative;
        derivative_abs_ext = {{(ENERGY_W-(SAMPLE_WIDTH+1)){1'b0}}, derivative_abs};
        derivative_energy = derivative_abs_ext * derivative_abs_ext;

        old_energy = energy_window[window_ptr];
        integrated_next = integrated_energy +
            {{(INTEGRAL_W-ENERGY_W){1'b0}}, derivative_energy} -
            {{(INTEGRAL_W-ENERGY_W){1'b0}}, old_energy};
        if (window_count < WINDOW_COUNT_W'(WINDOW_SAMPLES))
            integrated_next = integrated_energy +
                {{(INTEGRAL_W-ENERGY_W){1'b0}}, derivative_energy};

        detection_threshold = noise_level + ((signal_level - noise_level) >> 2);
        if (signal_level <= noise_level)
            detection_threshold = noise_level;

        remainder_shifted = {remainder[31:0], dividend[31-divider_step]};
        quotient_next = quotient;
        remainder_next = remainder_shifted;
        if (remainder_shifted >= {1'b0, divisor}) begin
            remainder_next = remainder_shifted - {1'b0, divisor};
            quotient_next[31-divider_step] = 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            previous_sample <= '0;
            window_ptr <= '0;
            window_count <= '0;
            integrated_energy <= '0;
            signal_level <= '0;
            noise_level <= '0;
            candidate_peak <= '0;
            in_candidate <= 1'b0;
            baseline_initialized <= 1'b0;
            refractory_count <= '0;
            samples_since_qrs <= '0;
            have_previous_qrs <= 1'b0;
            qrs_valid <= 1'b0;
            qrs_sample_interval <= '0;
            heart_rate_valid <= 1'b0;
            heart_rate_bpm <= '0;
            divider_busy <= 1'b0;
            divider_step <= '0;
            dividend <= '0;
            quotient <= '0;
            remainder <= '0;
            divisor <= '0;
            for (i = 0; i < WINDOW_SAMPLES; i = i + 1)
                energy_window[i] <= '0;
        end else begin
            qrs_valid <= 1'b0;
            heart_rate_valid <= 1'b0;

            if (sample_valid) begin
                previous_sample <= sample_in;
                energy_window[window_ptr] <= derivative_energy;
                integrated_energy <= integrated_next;
                if (window_ptr == WINDOW_PTR_W'(WINDOW_SAMPLES - 1))
                    window_ptr <= '0;
                else
                    window_ptr <= window_ptr + 1'b1;
                if (window_count < WINDOW_COUNT_W'(WINDOW_SAMPLES))
                    window_count <= window_count + 1'b1;

                // Establish a noise floor while the integration window fills.
                // Starting the threshold at zero makes any real ECG's nonzero
                // baseline look like one indefinitely long QRS candidate.
                if (!baseline_initialized) begin
                    // Use the registered envelope here, rather than the
                    // same-cycle derivative/square/integrator result. This
                    // keeps the QRS startup path within the 50 MHz PL budget.
                    noise_level <= integrated_energy;
                    if (window_count >= WINDOW_COUNT_W'(WINDOW_SAMPLES - 1))
                        baseline_initialized <= 1'b1;
                end

                if (refractory_count != 0)
                    refractory_count <= refractory_count - 1'b1;
                if (samples_since_qrs != 32'hffff_ffff)
                    samples_since_qrs <= samples_since_qrs + 1'b1;

                // Track a threshold excursion and use its local maximum as
                // the beat location. Adaptive signal/noise estimates follow
                // the classic 1/4 signal and 1/8 noise update rates.
                if (baseline_initialized && !in_candidate &&
                    integrated_next > detection_threshold) begin
                    in_candidate <= 1'b1;
                    candidate_peak <= integrated_next;
                end else if (baseline_initialized && in_candidate) begin
                    if (integrated_next > candidate_peak)
                        candidate_peak <= integrated_next;
                    if (integrated_next <= detection_threshold) begin
                        in_candidate <= 1'b0;
                        if ((candidate_peak > detection_threshold) &&
                            (refractory_count == 0)) begin
                            if (candidate_peak >= signal_level)
                                signal_level <= signal_level +
                                    ((candidate_peak - signal_level) >> 2);
                            else
                                signal_level <= signal_level -
                                    ((signal_level - candidate_peak) >> 2);
                            qrs_valid <= 1'b1;
                            refractory_count <= REFRAC_SAMPLES;
                            qrs_sample_interval <= have_previous_qrs ?
                                samples_since_qrs + 1'b1 : 32'd0;

                            if (have_previous_qrs && !divider_busy &&
                                ((samples_since_qrs + 1'b1) >= MIN_RR_SAMPLES) &&
                                ((samples_since_qrs + 1'b1) <= MAX_RR_SAMPLES)) begin
                                dividend <= 60 * SAMPLE_RATE_HZ;
                                divisor <= samples_since_qrs + 1'b1;
                                quotient <= '0;
                                remainder <= '0;
                                divider_step <= 0;
                                divider_busy <= 1'b1;
                            end
                            samples_since_qrs <= 0;
                            have_previous_qrs <= 1'b1;
                        end else begin
                            if (candidate_peak >= noise_level)
                                noise_level <= noise_level +
                                    ((candidate_peak - noise_level) >> 3);
                            else
                                noise_level <= noise_level -
                                    ((noise_level - candidate_peak) >> 3);
                        end
                    end
                end else if (baseline_initialized) begin
                    // Track the background envelope slowly in both directions.
                    // This follows baseline/noise changes without following a
                    // short QRS excursion or requiring a multiplier.
                    // Track the previous registered envelope. Using
                    // integrated_next here chains derivative squaring,
                    // integration and a wide noise update in one cycle.
                    if (integrated_energy >= noise_level)
                        noise_level <= noise_level + ((integrated_energy - noise_level) >> 8);
                    else
                        noise_level <= noise_level - ((noise_level - integrated_energy) >> 8);
                end
            end

            if (divider_busy) begin
                quotient <= quotient_next;
                remainder <= remainder_next;
                if (divider_step == 31) begin
                    divider_busy <= 1'b0;
                    if (quotient_next > MAX_BPM)
                        heart_rate_bpm <= 16'(MAX_BPM);
                    else if (quotient_next < MIN_BPM)
                        heart_rate_bpm <= 16'(MIN_BPM);
                    else
                        heart_rate_bpm <= quotient_next[15:0];
                    heart_rate_valid <= 1'b1;
                end else begin
                    divider_step <= divider_step + 1'b1;
                end
            end
        end
    end
endmodule
