//go:build qdrantsdk

// Same four ops as client.go — health check, ensure collection, count, upsert,
// search — but through the official SDK (github.com/qdrant/go-client) over gRPC
// on 6334 instead of hand-rolled REST on 6333. Behind the `qdrantsdk` build tag
// so the default build stays zero-dependency:
//
//	go get github.com/qdrant/go-client      # already in go.mod once fetched
//	go build -tags qdrantsdk ./...
//	go vet   -tags qdrantsdk ./...
//
// Types are protobuf-generated — build requests with the SDK's constructors
// (NewVectorsConfig, NewVectors, NewValueMap, NewQuery, …) and PtrOf for
// pointer fields instead of raw maps and JSON tags. No JSON to hand-build here,
// the SDK owns the wire format.
//
// Method set and the Point / SearchHit types match the REST client exactly, so
// swapping rag.Store onto this one is a one-line change.
package qdrant

import (
	"context"
	"fmt"

	"github.com/qdrant/go-client/qdrant"
)

// SDKClient is the official-SDK counterpart to Client.
type SDKClient struct {
	client *qdrant.Client
}

// NewSDK dials Qdrant over gRPC — port 6334, not the REST client's 6333.
func NewSDK(host string, port int) (*SDKClient, error) {
	c, err := qdrant.NewClient(&qdrant.Config{Host: host, Port: port})
	if err != nil {
		return nil, fmt.Errorf("dial Qdrant gRPC at %s:%d: %w", host, port, err)
	}
	return &SDKClient{client: c}, nil
}

// Ping verifies Qdrant is reachable, via a typed RPC instead of GET /healthz.
func (c *SDKClient) Ping(ctx context.Context) error {
	if _, err := c.client.HealthCheck(ctx); err != nil {
		return fmt.Errorf("cannot reach Qdrant: %w", err)
	}
	return nil
}

// EnsureCollection creates the collection if it doesn't exist. CollectionExists
// and CreateCollection are first-class SDK methods here, vector config built
// from typed constructors instead of a raw JSON body.
func (c *SDKClient) EnsureCollection(ctx context.Context, name string, dim int, distance string) error {
	exists, err := c.client.CollectionExists(ctx, name)
	if err != nil {
		return err
	}
	if exists {
		return nil
	}
	return c.client.CreateCollection(ctx, &qdrant.CreateCollection{
		CollectionName: name,
		VectorsConfig: qdrant.NewVectorsConfig(&qdrant.VectorParams{
			Size:     uint64(dim),
			Distance: toDistance(distance),
		}),
	})
}

// Count returns how many points are stored. Exact is a *bool here, hence PtrOf.
func (c *SDKClient) Count(ctx context.Context, name string) (int, error) {
	n, err := c.client.Count(ctx, &qdrant.CountPoints{
		CollectionName: name,
		Exact:          qdrant.PtrOf(true),
	})
	if err != nil {
		return 0, err
	}
	return int(n), nil
}

// Upsert writes points, each assembled into a *qdrant.PointStruct via
// NewIDNum / NewVectors / NewValueMap instead of marshalling straight to JSON.
func (c *SDKClient) Upsert(ctx context.Context, name string, points []Point) error {
	pts := make([]*qdrant.PointStruct, 0, len(points))
	for _, p := range points {
		pts = append(pts, &qdrant.PointStruct{
			Id:      qdrant.NewIDNum(p.ID),
			Vectors: qdrant.NewVectors(p.Vector...),
			Payload: qdrant.NewValueMap(p.Payload),
		})
	}
	_, err := c.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: name,
		Wait:           qdrant.PtrOf(true),
		Points:         pts,
	})
	return err
}

// Search returns the topK nearest vectors to query, via the SDK's unified Query
// API, translated back into the same SearchHit shape the rest of the app uses.
func (c *SDKClient) Search(ctx context.Context, name string, query []float32, topK int) ([]SearchHit, error) {
	res, err := c.client.Query(ctx, &qdrant.QueryPoints{
		CollectionName: name,
		Query:          qdrant.NewQuery(query...),
		Limit:          qdrant.PtrOf(uint64(topK)),
		WithPayload:    qdrant.NewWithPayload(true),
	})
	if err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, len(res))
	for _, sp := range res {
		hits = append(hits, SearchHit{
			Score:   sp.GetScore(),
			Payload: payloadToMap(sp.GetPayload()),
		})
	}
	return hits, nil
}

func toDistance(s string) qdrant.Distance {
	switch s {
	case "Dot":
		return qdrant.Distance_Dot
	case "Euclid", "Euclidean":
		return qdrant.Distance_Euclid
	default:
		return qdrant.Distance_Cosine
	}
}

// payloadToMap converts a protobuf Value map into the plain map[string]any
// client.go returns from JSON, so both clients look the same to rag.Store.
func payloadToMap(in map[string]*qdrant.Value) map[string]any {
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = valueToAny(v)
	}
	return out
}

func valueToAny(v *qdrant.Value) any {
	switch k := v.GetKind().(type) {
	case *qdrant.Value_StringValue:
		return k.StringValue
	case *qdrant.Value_IntegerValue:
		return int(k.IntegerValue)
	case *qdrant.Value_DoubleValue:
		return k.DoubleValue
	case *qdrant.Value_BoolValue:
		return k.BoolValue
	case *qdrant.Value_ListValue:
		items := k.ListValue.GetValues()
		out := make([]any, 0, len(items))
		for _, e := range items {
			out = append(out, valueToAny(e))
		}
		return out
	case *qdrant.Value_StructValue:
		return payloadToMap(k.StructValue.GetFields())
	default:
		return nil
	}
}
