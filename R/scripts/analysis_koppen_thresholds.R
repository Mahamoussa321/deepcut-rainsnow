# ================================================================
# DeepCut Rain–Snow Figures
# ================================================================

suppressPackageStartupMessages({
  pacman::p_load(
    tidyverse, RColorBrewer, viridis, scales, ggtext,
    rnaturalearth, rnaturalearthdata,
    gridExtra, patchwork, grid,
    terra, sf, tidyterra, scico, units
  )
})

FIG_DIR <- ("R/figures")
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------------------
# Figure 1: Köppen–Geiger Climate Map
# -----------------------------------------------------------------------------
koppen_data <- read.table(
  "data/Koeppen-Geiger-ASCII.txt",
  header = TRUE, sep = "", stringsAsFactors = FALSE
) |>
  mutate(
    Broad_Cls        = substr(Cls, 1, 1),
    Intermediate_Cls = substr(Cls, 1, 2),
    Detailed_Cls     = substr(Cls, 1, 3),
    IntermediateID   = as.integer(as.factor(Intermediate_Cls))
  )

intermediate_levels <- data.frame(
  value = sort(unique(koppen_data$IntermediateID)),
  label = sort(unique(koppen_data$Intermediate_Cls))
)

koppen_raster <- rast(koppen_data[, c("Lon", "Lat", "IntermediateID")],
                      type = "xyz")
koppen_raster <- as.factor(koppen_raster)
levels(koppen_raster) <- intermediate_levels

p_koppen <- ggplot() +
  geom_spatraster(data = koppen_raster, aes(fill = label)) +
  scale_fill_scico_d(palette = "batlow", name = "Climate Zone",
                     na.translate = FALSE) +
  coord_equal() +
  theme_minimal() +
  theme(
    axis.text = element_blank(),
    axis.title = element_blank(),
    axis.ticks = element_blank(),
    panel.grid = element_blank(),
    panel.background = element_rect(fill = "darkgray", color = NA),
    plot.background  = element_rect(fill = "white", color = "black", 
                                    linewidth = 1),
    legend.position  = "bottom",
    legend.title     = element_text(size = 16),
    legend.text      = element_text(size = 14)
  ) +
  guides(fill = guide_legend(nrow = 1))
p_koppen 
ggsave(file.path(FIG_DIR, "koppen.png"), p_koppen, width = 8, height = 5,
       dpi = 600)

# -----------------------------------------------------------------------------
# Figure 3: Air_Temp Threshold by Climate Group
# -----------------------------------------------------------------------------
cut_point <- readr::read_csv(
  "outputs/SF/full_predictions.csv",
  show_col_types = FALSE
)|>

 mutate(
    Date         = as.Date(Date),
    Cls2         = substr(Cls, 1, 2),
    Cls3         = substr(Cls, 1, 1),
    ClimateGroup = dplyr::recode(
      Cls3,
      "A" = "A (Tropical)",
      "B" = "B (Arid)",
      "C" = "C (Temperate)",
      "D" = "D (Cold)",
      "E" = "E (Polar)",
      .default = NA_character_
    )
  )


p_wbt <- ggplot(cut_point, aes(Date, Air_Temp_Threshold,
                               color = ClimateGroup)) +
  geom_smooth(se = FALSE) +
  theme_minimal() +
  labs(x = "Date", y = "Air-Temp threshold (°C)", color = "ClimateGroup") +
  theme(
    legend.position  = "top",
    legend.direction = "horizontal",
    legend.title     = element_text(size = 14),
    legend.text      = element_text(size = 14),
    panel.border     = element_rect(color = "black", fill = NA, linewidth = 0.8)
  )
p_wbt 

ggsave(file.path(FIG_DIR, "Air_Temp_by_climate_group.png"), p_wbt, width = 8,
       height = 5, dpi = 600)

# -----------------------------------------------------------------------------
# Figure 4: Spatial Maps of Thresholds
# -----------------------------------------------------------------------------
world <- ne_countries(scale = "medium", returnclass = "sf")

make_threshold_map <- function(data, var, legend_title, outfile, limits, breaks) {
  station_summary <- data |>
    filter(!is.na(.data[[var]]), !is.na(Longitude), !is.na(Latitude)) |>
    group_by(Longitude, Latitude) |>
    summarise(mean_val = mean(.data[[var]], na.rm = TRUE), .groups = "drop") |>
    # keep Northern Hemisphere only (matches your coord limits)
    filter(Latitude >= 0)
  
  stations_sf <- st_as_sf(station_summary, coords = c("Longitude", "Latitude"), crs = 4326)
  
  p <- ggplot(world) +
    geom_sf(fill = "gray80", color = "gray50", linewidth = 0.2) +
    geom_sf(data = stations_sf, aes(color = mean_val), size = 0.7) +
    scale_color_viridis_c(
      name   = legend_title,
      option = "plasma",
      limits = limits,
      breaks = breaks,
      oob    = scales::squish
    ) +
    coord_sf(xlim = c(-180, 180), ylim = c(0, 90), expand = FALSE) +
    theme_minimal() +
    theme(
      legend.position  = "bottom",
      legend.direction = "horizontal",
      legend.title     = element_text(size = 14),
      legend.text      = element_text(size = 14),
      panel.border     = element_rect(color = "black", fill = NA, linewidth = 0.8)
    ) +
    guides(color = guide_colorbar(
      direction = "horizontal",
      barwidth = unit(8, "cm"),
      barheight = unit(0.5, "cm"),
      title.position = "left",
      title.vjust = 0.5,
      title.hjust = 1,
      label.position = "bottom"
    ))
  
  ggsave(outfile, p, width = 8, height = 5, dpi = 600)
  p
}


make_threshold_map(cut_point, "Air_Temp_Threshold",    
                   "Mean Air Temp Threshold (°C)",
                   file.path(FIG_DIR, "map_air_temp.png"),
                   limits = c(-2, 1), breaks = seq(-2, 1, by = 0.5))
make_threshold_map(cut_point, "Wet_Bulb_Temp_Threshold", 
                   "Mean Wet-bulb Threshold (°C)",
                   file.path(FIG_DIR, "map_wet_bulb.png"),
                   limits = c(-3, 0), breaks = seq(-3, 0, by = 0.5))
make_threshold_map(cut_point, "Dewpoint_Threshold",   
                   "Mean Dewpoint Threshold (°C)",
                   file.path(FIG_DIR, "map_dewpoint.png"),
                   limits = c(-8, -3), breaks = seq(-8, -3, by = 1))

# -----------------------------------------------------------------------------
# Figure 5: Station Comparison (Highest vs Lowest)
# -----------------------------------------------------------------------------

var_col <- "Air_Temp_Threshold"   
min_obs_per_year = 27           
target_years <- 1978:2007          

cut_point_D <- cut_point |>
  mutate(
    Date = as.Date(Date),
    Cls3 = substr(Cls, 1, 1),
    Station_ID = sprintf("Lon:%.2f_Lat:%.2f", round(Longitude, 2), round(Latitude, 2))
  ) |>
  filter(Cls3 == "C")

stopifnot(nrow(cut_point_D) > 0)

# -----------------------------
# Station-year coverage
# Keep stations that have >= min_obs_per_year in *every* target year
# -----------------------------
station_year_counts <- cut_point_D |>
  mutate(YEAR = year(Date)) |>
  count(Station_ID, YEAR, name = "n_year")

complete_stations <- station_year_counts |>
  mutate(ok = (YEAR %in% target_years) & (n_year >= min_obs_per_year)) |>
  group_by(Station_ID) |>
  summarise(
    n_years_ok   = sum(ok & YEAR %in% target_years),
    total_obs_ok = sum(n_year[ok], na.rm = TRUE),
    .groups = "drop"
  ) |>
  filter(n_years_ok == length(target_years))  # has all 30 years

if (nrow(complete_stations) < 2L) {
  stop("Fewer than two D-climate stations have ≥ ", min_obs_per_year,
       " obs in EACH of the ", length(target_years), " years.")
}


station_summ <- cut_point_D |>
  semi_join(complete_stations, by = "Station_ID") |>
  mutate(YEAR = year(Date)) |>
  filter(YEAR %in% target_years) |>
  group_by(Station_ID) |>
  summarise(
    mean_threshold = mean(.data[[var_col]], na.rm = TRUE),
    obs_count      = n(),
    .groups = "drop"
  ) |>
  filter(!is.na(mean_threshold))

top_station    <- station_summ |> arrange(desc(mean_threshold)) |> slice(1)
bottom_station <- station_summ |> arrange(     mean_threshold ) |> slice(1)


extreme_ids <- c(top_station$Station_ID, bottom_station$Station_ID)

extreme_data <- cut_point_D |>
  filter(Station_ID %in% extreme_ids) |>
  mutate(
    YEAR = year(Date),
    Station_Type  = ifelse(Station_ID == top_station$Station_ID, "HIGHEST", "LOWEST"),
    Station_Label = ifelse(Station_ID == top_station$Station_ID,
                           "High-Threshold Station (Csb)",
                           "Low-Threshold Station (Cfa)")
  ) |>
  filter(YEAR %in% target_years)

y_vals <- extreme_data[[var_col]]
rng <- range(y_vals, na.rm = TRUE)
pad <- diff(rng); if (!is.finite(pad) || pad == 0) pad <- 1
y_min <- rng[1] - 0.1 * pad
y_max <- rng[2] + 0.1 * pad

y_lab <- if (var_col == "Air_Temp_Threshold") {
  "Air Temperature Threshold (°C)"
} else if (var_col == "Wet_Bulb_Temp_Threshold") {
  "Wet-Bulb Temperature Threshold (°C)"
} else {
  sprintf("%s (°C)", var_col)
}

p_final <- ggplot(extreme_data, aes(x = Date, y = .data[[var_col]])) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.8,
             linewidth = 0.8) +
  geom_smooth(aes(color = Station_Type), method = "loess", span = 0.3,
              se = TRUE, alpha = 0.15, linewidth = 1.8) +
  scale_color_manual(values = c("HIGHEST" = "#E74C3C", "LOWEST" = "#3498DB"),
                     labels = c("HIGHEST" = "High Cutting Point", 
                                "LOWEST" = "Low Cutting Point")) +
  facet_wrap(~ Station_Label, ncol = 2) +
  scale_x_date(
    limits = as.Date(c(paste0(min(target_years), "-01-01"),
                       paste0(max(target_years), "-12-31"))),
    date_breaks = "5 years", date_labels = "%Y",
    expand = expansion(mult = c(0.02, 0.02))
  ) +
  scale_y_continuous(labels = function(x) paste0(x, "°C"),
                     limits = c(y_min, y_max),
                     breaks = pretty_breaks(n = 6),
                     expand = expansion(mult = c(0.03, 0.03))) +
  labs(x = "Date", y = y_lab) +
  guides(color = "none") +
  theme_minimal() +
  theme(
    strip.text       = element_text(size = 14, face = "bold"),
    strip.background = element_rect(fill = "gray96", color = "gray85",
                                    linewidth = 0.6),
    axis.title       = element_text(size = 14, face = "bold"),
    axis.text        = element_text(size = 13),
    panel.border     = element_rect(color = "gray75", fill = NA, linewidth = 1.2)
  )

print(p_final)

ggsave(file.path(FIG_DIR, "station_comparison.png"), p_final, 
       width = 8, height = 5, dpi = 600)

# -----------------------------------------------------------------------------
# Figure 6: Error Rates by Climate Group
# -----------------------------------------------------------------------------
err_by_group <- cut_point |>
  filter(!is.na(ClimateGroup), !is.na(Rain_Phase), !is.na(y_pred_rain)) |>
  mutate(err = as.integer(Rain_Phase != y_pred_rain)) |>
  group_by(ClimateGroup) |>
  summarise(err_rate = mean(err), n = n(), .groups = "drop")

pal <- c("A (Tropical)"="#97B5A6","B (Arid)"="#F7D5D0","C (Temperate)"="#B4475B",
         "D (Cold)"="#4A7B5F","E (Polar)"="#1B4C56")

p_err <- ggplot(err_by_group, aes(ClimateGroup, err_rate, fill = ClimateGroup)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = percent(err_rate, accuracy = 0.1)),
            vjust = -0.5, fontface = "bold") +
  geom_text(aes(label = paste0("n=", round(n/1000), "k")), 
            vjust = 1.5, fontface = "italic") +
  scale_fill_manual(values = pal, guide = "none") +
  scale_y_continuous(labels = percent_format(accuracy = 1), 
                     limits = c(0, 0.10)) +
  labs(x = NULL, y = "Error Rate (%)") +
  theme_minimal(base_size = 16) +
  theme(
    panel.grid.major.x = element_blank(),
    panel.grid.minor   = element_blank(),
    axis.text.x        = element_text(size = 16, face = "bold"),
    axis.title.y       = element_text(size = 16, face = "bold")
  )
p_err

ggsave(file.path(FIG_DIR, "error_rates.png"), p_err, width = 8,
       height = 5, dpi = 600)