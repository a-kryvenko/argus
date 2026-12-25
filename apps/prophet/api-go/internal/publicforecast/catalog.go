// Package publicforecast defines forecast product contracts served by Prophet.
package publicforecast

import (
	_ "embed"
	"encoding/json"
	"slices"
)

//go:embed catalog.json
var definition []byte

type Variable struct {
	Name       string `json:"name"`
	Artifact   string `json:"artifact"`
	Column     string `json:"column"`
	Quantiles  bool   `json:"quantiles,omitempty"`
	Thresholds []int  `json:"thresholds,omitempty"`
}

type Product struct {
	Name           string     `json:"name"`
	HistoricalName string     `json:"historical_name,omitempty"`
	Format         string     `json:"format"`
	Verification   bool       `json:"verification,omitempty"`
	Horizon        int        `json:"horizon,omitempty"`
	Variables      []Variable `json:"variables,omitempty"`
	Artifacts      []string   `json:"artifacts"`
}

// Releases lists the regular products in publication status order.
// Products contains the time-series forecasts sharing a numeric forecast and metrics contract.
var (
	Releases []Product
	Products = make(map[string]Product)
	byName   = make(map[string]Product)
)

func init() {
	var catalog struct {
		Products []Product `json:"products"`
	}
	if err := json.Unmarshal(definition, &catalog); err != nil {
		panic(err)
	}
	for _, product := range catalog.Products {
		for _, variable := range product.Variables {
			if variableUnits[variable.Name] == "" {
				panic("undefined variable: " + variable.Name)
			}
			product.Artifacts = append(product.Artifacts, variable.Artifact)
		}
		if product.Format == "forecast" {
			Products[product.Name] = product
		}
		if product.Format != "fast" {
			Releases = append(Releases, product)
		}
		byName[product.Name] = product
	}
}

func Lookup(name string) (Product, bool) {
	product, ok := byName[name]
	return product, ok
}

func Metadata(product Product, available []string) *ForecastMetadata {
	variables := make(map[string]ForecastVariableMetadata)
	for _, variable := range product.Variables {
		if slices.Contains(available, variable.Name) {
			variables[variable.Name] = ForecastVariableMetadata{Unit: variableUnits[variable.Name]}
		}
	}
	return &ForecastMetadata{Variables: variables}
}
