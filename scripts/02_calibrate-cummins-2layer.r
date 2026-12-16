#!/usr/bin/env Rscript

# Goes through each of the models in turn and tunes the parameters of the
# Cummins two layer model.
#
# It will produce an output csv table of Cummins two layer parameters for each
# MIP era, which we will then put in impulse-response form for FaIR.
#
# Usage:
#   Rscript 02_calibrate-cummins-2layer.r [--era cmip6|cmip7|both]
#
# The default is both, which writes one table per era, calibrated to the first
# 150 years of each abrupt-4xCO2 run. For CMIP7 two further tables are written:
# one calibrated to the first 300 years (runs of at least 300 years), and one
# calibrated to the full length of each run longer than 300 years.
#
# References:
# Cummins, Cummins, D. P., Stephenson, D. B., & Stott, P. A. (2020). Optimal
# Estimation of Stochastic Energy Balance Model Parameters, Journal of Climate,
# 33(18), 7909-7926, https://doi.org/10.1175/JCLI-D-19-0589.1
#
# donaldcummins. (2021). donaldcummins/EBM: Optional quadratic penalty
# (v1.1.0). Zenodo. https://doi.org/10.5281/zenodo.5217975

message("Running R script for 2 layer model calibrations...")

# Use Donald Cummins' package
library(EBM)

# Choose which MIP era(s) to calibrate: --era cmip6, --era cmip7 or --era both
args <- commandArgs(trailingOnly = TRUE)
era <- "both"
i <- 1
while (i <= length(args)) {
	if (args[i] == "--era" && i < length(args)) {
		era <- args[i + 1]
		i <- i + 2
	} else if (startsWith(args[i], "--era=")) {
		era <- sub("^--era=", "", args[i])
		i <- i + 1
	} else {
		stop(paste("Unrecognised argument:", args[i],
			"\nUsage: Rscript 02_calibrate-cummins-2layer.r [--era cmip6|cmip7|both]"))
	}
}
era <- tolower(era)
if (!(era %in% c("cmip6", "cmip7", "both"))) {
	stop(paste("--era must be one of cmip6, cmip7 or both, not", era))
}
eras <- if (era == "both") c("cmip6", "cmip7") else era

# Initial guess for parameter values
inits2 <- list(
	gamma = 2,
	C = c(7.5, 75),
	kappa = c(1, 0.8),
	epsilon = 1.2,
	sigma_eta = 0.5,
	sigma_xi = 0.5,
	F_4xCO2 = 8
)

# Calibrate every run in input_data that has at least min_years of data, using
# the first n_years of it; n_years = NA uses the full length of each run.
calibrate <- function(input_data, mip_era, min_years, n_years, suffix) {
	# prepare empty output dataframe
	output <- data.frame(matrix(ncol = 14, nrow = 0))

	length_desc <- if (is.na(n_years)) {
		paste("the full length of runs longer than", min_years - 1, "years")
	} else {
		paste(n_years, "years")
	}
	message(paste("Calibrating", toupper(mip_era), "models to", length_desc, "..."))

	# grab models
	models = unique(input_data$climate_model)

	# iterate through models
	for (model in models) {
		runs <- input_data[
			(input_data$climate_model == model) &
			(input_data$variable == "tas"), 3
		]

		# iterate through runs of the same model for now, though we will probably
		# want to combine/downweight this in the final edition
		for (run in runs) {
			# number of years of data in this run: shorter runs are padded with NA
			tas_row <- input_data[
				(input_data$climate_model == model) &
				(input_data$variable == "tas") &
				(input_data$member_id == run), grepl("^X[0-9]+$", names(input_data))
			]
			n_avail <- sum(!is.na(unlist(tas_row)))
			if (n_avail < min_years) { next }
			year_cols <- paste0("X", 1:(if (is.na(n_years)) n_avail else n_years))

			rndt <- input_data[
				(input_data$climate_model == model) &
				(input_data$variable == "rndt") &
				(input_data$member_id == run), year_cols
			]
			rndt <- unname(rndt)

			tas <- input_data[
				(input_data$climate_model == model) &
				(input_data$variable ==  "tas") &
				(input_data$member_id == run), year_cols
			]
			tas <- unname(tas)

			tas <- unlist(tas)
			rndt <- unlist(rndt)

			# Try and achieve convergence: if it fails, use a different alpha and try again.
			# If it still fails, give up and move on.
			attempt <- 0
			success <- FALSE
			while (attempt < 5) {
				tryCatch(
					{
						check <- capture.output(
							result <- FitKalman(
								inits2,
								T1 = tas,
								N = rndt,
								alpha = 1e-05 * 10^attempt,
								maxeval=20000)$p
							)
						success <- TRUE
						print(check)
					},
					error = function(c) {
						message(paste(model, "did not converge or ran out of iterations"))
						message("Here's the original error message from FitKalman:")
						message(c)
						if (attempt < 4) {
							message(paste("Trying again with more liberal quadratic penalty (alpha) = ", 1e-05 * 10^attempt))
						}
						else {
							message(paste("This isn't going to work, is it? I'm giving up for", model))
						}
					}
				)
				if (success) { break }
				attempt <- attempt + 1
			}
			if (!success) {
				message(paste("I am excluding" , model, run, "from my table of results."))
				next
			}

			conv <- TRUE
			nit <- strsplit(check, " ")[[1]][5]

			row_out <- c(
				model,
				run,
				conv,
				nit,
				result$gamma,
				result$C[1],
				result$C[2],
				result$kappa[1],
				result$kappa[2],
				result$epsilon,
				result$sigma_eta,
				result$sigma_xi,
				result$F_4xCO2,
				length(year_cols)
			)

			output <- rbind(output, row_out)
		}
	}

	# rename columns away from random defaults
	names = c("model", "run", "conv", "nit", "gamma", "C1", "C2", "kappa1",
		"kappa2", "epsilon", "sigma_eta", "sigma_xi", "F_4xCO2", "n_years")
	if (nrow(output) > 0) {
		colnames(output) <- names
	} else {
		output <- setNames(data.frame(matrix(ncol = 14, nrow = 0)), names)
	}
	# the number of years only varies between runs in the full-length calibration
	if (!is.na(n_years)) {
		output$n_years <- NULL
	}

	# save output
	write.csv(
	    output,
	    file.path("..", "output", "calibrations", paste0("4xCO2_cummins_ebm2_", mip_era, suffix, ".csv")),
	    row.names=FALSE
	)
}

for (mip_era in eras) {
	# Get the precalculated 4xCO2 N and T data
	input_data <- read.csv(file.path("..", "output", "calibrations", paste0("4xCO2_", mip_era, ".csv")))

	calibrate(input_data, mip_era, min_years = 150, n_years = 150, suffix = "")

	# For CMIP7, also calibrate to longer periods
	if (mip_era == "cmip7") {
		calibrate(input_data, mip_era, min_years = 300, n_years = 300, suffix = "_300yr")
		calibrate(input_data, mip_era, min_years = 301, n_years = NA, suffix = "_full")
	}
}
