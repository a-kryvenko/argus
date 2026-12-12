module github.com/a-kryvenko/argus/apps/api/api-go

go 1.25.0

require gopkg.in/yaml.v3 v3.0.1

require github.com/danielgtaylor/huma/v2 v2.38.0

require github.com/a-kryvenko/argus/apps/prophet/api-go/publicforecast v0.0.0

require github.com/a-kryvenko/argus/observationcatalog v0.0.0

replace github.com/a-kryvenko/argus/apps/prophet/api-go/publicforecast => ../../prophet/api-go/publicforecast

replace github.com/a-kryvenko/argus/observationcatalog => ../../../packages/clio-contracts/src/clio_contracts/observationcatalog
