# Containers

Generated from [workspace.dsl](../../workspace.dsl). Do not edit by hand.

Arrows show requests or storage access, not response data.

```mermaid
graph TB
  linkStyle default fill:#ffffff

  subgraph diagram ["Container View: Argus Sunwatch"]
    style diagram fill:#ffffff,stroke:#ffffff

    1["User<br/>[Person]<br/>Explores space weather and<br />forecasts"]
    style 1 fill:#eff6ff,stroke:#a7acb2,color:#172554
    2["External API client<br/>[Software System]<br/>Consumes public contracts"]
    style 2 fill:#eff6ff,stroke:#a7acb2,color:#172554
    3["Observation providers<br/>[Software System]<br/>SWPC, OMNI, JSOC, GONG and<br />other sources"]
    style 3 fill:#eff6ff,stroke:#a7acb2,color:#172554
    4["Message delivery<br/>[Software System]<br/>Resend and browser push<br />services"]
    style 4 fill:#eff6ff,stroke:#a7acb2,color:#172554

    subgraph 5 ["Argus Sunwatch"]
      style 5 fill:#ffffff,stroke:#a7acb2,color:#a7acb2

      10["Clio worker<br/>[Container: Python]<br/>Live scouts, backfill,<br />normalization and cleanup"]
      style 10 fill:#eff6ff,stroke:#a7acb2,color:#172554
      11["Prophet HTTP<br/>[Container: Python / HTTP]<br/>Stored releases, status and<br />verification summaries"]
      style 11 fill:#eff6ff,stroke:#a7acb2,color:#172554
      12["Prophet cron jobs<br/>[Container: cron / Python CLI]<br/>Input snapshots, product<br />calculations, publication and<br />verification"]
      style 12 fill:#eff6ff,stroke:#a7acb2,color:#172554
      13["Intelligence HTTP<br/>[Container: Python / HTTP]<br/>Spacecraft, density<br />advisories and journal using<br />intelligence-core"]
      style 13 fill:#eff6ff,stroke:#a7acb2,color:#172554
      14["Intelligence worker<br/>[Container: cron / Python CLI]<br/>Scheduled density advisories<br />and release integration"]
      style 14 fill:#eff6ff,stroke:#a7acb2,color:#172554
      15[("API database<br/>[Container: PostgreSQL / argus_api]<br/>Sessions, usage statistics<br />and notifications")]
      style 15 fill:#dbeafe,stroke:#99a3b1,color:#172554
      16[("Clio database<br/>[Container: PostgreSQL / clio]<br/>Raw and hourly observations,<br />raw snapshots and file<br />registry")]
      style 16 fill:#dbeafe,stroke:#99a3b1,color:#172554
      17[("Prophet database<br/>[Container: PostgreSQL / prophet]<br/>Snapshots, forecasts,<br />releases and verification<br />records")]
      style 17 fill:#dbeafe,stroke:#99a3b1,color:#172554
      18[("Intelligence database<br/>[Container: PostgreSQL / intelligence]<br/>Spacecraft, assessments,<br />retained forecast inputs and<br />events")]
      style 18 fill:#dbeafe,stroke:#99a3b1,color:#172554
      19["Original file archive<br/>[Container: S3]<br/>AIA, HMI, GONG and DONKI<br />originals; owned by Clio"]
      style 19 fill:#fef3c7,stroke:#b1aa8b,color:#172554
      20["Model artifacts<br/>[Container: Files]<br/>Configured inference bundles;<br />deployed explicitly"]
      style 20 fill:#fef3c7,stroke:#b1aa8b,color:#172554
      21["Historical model metrics<br/>[Container: Files]<br/>Static evaluation outputs;<br />separate from operational<br />verification"]
      style 21 fill:#fef3c7,stroke:#b1aa8b,color:#172554
      6["Web<br/>[Container: Next.js]<br/>Observation and forecast UI"]
      style 6 fill:#eff6ff,stroke:#a7acb2,color:#172554
      7["Public API<br/>[Container: Python / HTTP]<br/>Public contracts,<br />authentication and usage<br />statistics"]
      style 7 fill:#eff6ff,stroke:#a7acb2,color:#172554
      8["Dashboard worker<br/>[Container: Python]<br/>Space weather notifications<br />by email and push"]
      style 8 fill:#eff6ff,stroke:#a7acb2,color:#172554
      9["Clio HTTP<br/>[Container: Python / HTTP]<br/>Stored observations and<br />checksum-verified original<br />files"]
      style 9 fill:#eff6ff,stroke:#a7acb2,color:#172554
    end

    1-. "Explores observations and<br />forecasts<br/>[HTTPS]" .->6
    2-. "Reads public contracts<br/>[HTTPS]" .->7
    6-. "Reads observations, forecasts<br />and assessments<br/>[HTTP]" .->7
    7-. "Reads observations<br/>[HTTP]" .->9
    7-. "Reads forecasts and<br />verification summaries<br/>[HTTP]" .->11
    7-. "Reads spacecraft and<br />advisories; requests<br />assessment<br/>[HTTP]" .->13
    7-. "Reads and writes sessions and<br />usage<br/>[SQL]" .->15
    7-. "Reads historical evaluation<br />metrics<br/>" .->21
    7-. "Sends account emails<br/>[SMTP]" .->4
    8-. "Reads observations<br/>[HTTP]" .->9
    8-. "Reads forecasts<br/>[HTTP]" .->11
    8-. "Reads choices; stores events<br />and deliveries<br/>[SQL]" .->15
    8-. "Sends notifications<br/>[SMTP / Web Push]" .->4
    10-. "Fetches observations and<br />original files<br/>[HTTP]" .->3
    10-. "Writes and prepares<br />observations<br/>[SQL]" .->16
    10-. "Writes original files<br/>" .->19
    9-. "Reads stored observations and<br />receipts<br/>[SQL]" .->16
    9-. "Reads catalog and serves<br />original files<br/>" .->19
    12-. "Reads observations and<br />downloads originals<br/>[HTTP]" .->9
    12-. "Loads configured model<br />bundles<br/>" .->20
    12-. "Stores snapshots, releases<br />and verification<br/>[SQL]" .->17
    11-. "Reads stored releases and<br />verification<br/>[SQL]" .->17
    13-. "Reads published density and<br />CME releases<br/>[HTTP]" .->11
    13-. "Stores and reads spacecraft,<br />assessments, inputs and<br />events<br/>[SQL]" .->18
    14-. "Polls published forecast<br />releases<br/>[HTTP]" .->11
    14-. "Stores assessments, inputs<br />and events<br/>[SQL]" .->18

  end
```

[Architecture overview](../../README.md)
