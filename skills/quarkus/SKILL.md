---
name: quarkus
description: Build and review Quarkus applications in Java. Use when writing REST endpoints, CDI beans, Hibernate ORM with Panache, configuration, tests or native builds in Quarkus, or when code mixes Quarkus 2, 3 and 4 APIs.
license: MIT
metadata:
  targets: "Quarkus 4.0, with 3.x LTS differences noted"
  reviewed: "2026-12-23"
---

# Quarkus

Check the Quarkus version in the build file first. Quarkus 3 LTS releases are still supported, and version 4 changes several packages. To upgrade a project, run `quarkus update` or use the official [quarkus-update skill](https://github.com/quarkusio/skills).

## Version differences

| Topic | Quarkus 3 | Quarkus 4 |
|---|---|---|
| Java | 17+ | 21+, with 25 recommended |
| Jackson classes | `com.fasterxml.jackson.databind` | `tools.jackson.databind`. Annotations stay in `com.fasterxml.jackson.annotation` |
| Customise JSON | `ObjectMapperCustomizer` | `JsonMapperBuilderCustomizer` |
| Load data in dev and test | `import.sql` | `data.sql`, plus `schema.sql` for schema changes. `import.sql` is deprecated, and mixing them fails the build |
| Create the schema | `quarkus.hibernate-orm.database.generation` | `quarkus.hibernate-orm.schema-management.strategy` |
| Default bean | `@DefaultBean` | `@Reserve` with `@Priority(0)` |
| gRPC port | 9000 by default | The main HTTP port |
| Oldest PostgreSQL assumed | Older versions | 16, unless you set `quarkus.datasource.db-version` |

In both versions, use `jakarta.*` imports, not `javax.*`. Use the `quarkus-rest` extensions, not `quarkus-resteasy`, and never mix the two. Use `quarkus-junit`, not the old `quarkus-junit5` name.

## Beans and configuration

- Use `@ApplicationScoped` by default. Use `@Singleton` only when you need no proxy, because Quarkus can't mock it with `@InjectMock` by default.
- Use constructor injection. `@Inject` is optional when there's one constructor. If you use field injection, don't make the field `private`, because that needs reflection in native builds.
- Quarkus removes beans nothing injects. If you look a bean up in code, mark it `@Unremovable`.
- Group settings in a `@ConfigMapping` interface. Startup then fails if a required value is missing.
- Some settings are fixed when the app is built, such as `quarkus.datasource.db-kind`. Changing them at runtime has no effect. The configuration guide marks them with a lock icon.
- Set values for one profile with a prefix, such as `%prod.` or `%test.`. Pass secrets as environment variables.

## REST, database and transactions

- A method that returns a normal object runs on a worker thread, where blocking is fine. A method that returns `Uni` or `Multi` runs on the event loop, where it isn't. Add `@Blocking` or `@RunOnVirtualThread` if it must block.
- Don't choose reactive by default. Normal code with a JDBC driver is simpler and fast enough for most services.
- Return records, not entities. Entities expose every column and can fail on lazy fields.
- Put `@Transactional` on the method that owns the work. It only applies when another bean calls it, not on a call through `this`.
- Entities loaded in a transaction save themselves. Call `persist()` only for new ones.
- Load relations with `join fetch` or an entity graph to avoid N+1 queries.
- Use Flyway or Liquibase in production. Use `drop-and-create` only in dev and test.

```java
// src/main/java/org/acme/Fruit.java
package org.acme;

import io.quarkus.hibernate.orm.panache.PanacheRepository;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.Id;
import java.util.Optional;

@Entity
public class Fruit {

    @Id
    @GeneratedValue
    Long id;

    @Column(nullable = false, unique = true)
    String name;

    protected Fruit() {
    }

    Fruit(String name) {
        this.name = name;
    }

    @ApplicationScoped
    public static class Repository implements PanacheRepository<Fruit> {

        Optional<Fruit> findByName(String name) {
            return find("name", name).firstResultOptional();
        }
    }
}
```

```java
// src/main/java/org/acme/FruitService.java
package org.acme;

import io.smallrye.config.ConfigMapping;
import io.smallrye.config.WithDefault;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.transaction.Transactional;
import java.util.List;

@ApplicationScoped
public class FruitService {

    @ConfigMapping(prefix = "fruits")
    public interface Config {

        @WithDefault("50")
        int pageSize();
    }

    public static class DuplicateFruitException extends RuntimeException {

        DuplicateFruitException(String name) {
            super("Fruit already exists: " + name);
        }
    }

    private final Fruit.Repository fruits;
    private final Config config;

    FruitService(Fruit.Repository fruits, Config config) {
        this.fruits = fruits;
        this.config = config;
    }

    @Transactional
    public List<FruitResource.View> list(int page) {
        return fruits.find("order by name")
                .page(page, config.pageSize())
                .stream()
                .map(FruitResource.View::of)
                .toList();
    }

    @Transactional
    public FruitResource.View add(String name) {
        if (fruits.findByName(name).isPresent()) {
            throw new DuplicateFruitException(name);
        }
        Fruit fruit = new Fruit(name);
        fruits.persist(fruit);
        return FruitResource.View.of(fruit);
    }
}
```

```java
// src/main/java/org/acme/FruitResource.java
package org.acme;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.PositiveOrZero;
import jakarta.validation.constraints.Size;
import jakarta.ws.rs.DefaultValue;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.POST;
import jakarta.ws.rs.Path;
import java.util.List;
import org.jboss.resteasy.reactive.ResponseStatus;
import org.jboss.resteasy.reactive.RestQuery;
import org.jboss.resteasy.reactive.RestResponse;
import org.jboss.resteasy.reactive.server.ServerExceptionMapper;

@Path("/fruits")
public class FruitResource {

    public record Create(@NotBlank @Size(max = 100) String name) {
    }

    public record View(Long id, String name) {

        static View of(Fruit fruit) {
            return new View(fruit.id, fruit.name);
        }
    }

    private final FruitService service;

    FruitResource(FruitService service) {
        this.service = service;
    }

    @GET
    public List<View> list(@RestQuery @DefaultValue("0") @PositiveOrZero int page) {
        return service.list(page);
    }

    @POST
    @ResponseStatus(201)
    public View add(@Valid Create request) {
        return service.add(request.name());
    }

    @ServerExceptionMapper
    RestResponse<Void> duplicate(FruitService.DuplicateFruitException e) {
        return RestResponse.status(RestResponse.Status.CONFLICT);
    }
}
```

The check for a duplicate gives a clear error. The unique column is what stops two requests adding the same name at once.

## Tests

- Use `@QuarkusTest` for most tests. It starts the app once and shares it, so clean up data between tests.
- Leave the test database URL unset, and Dev Services starts a database for you. PostgreSQL needs Docker or Podman, and H2 doesn't.
- Test with the same database type as production. H2 behaves differently.
- `@TestTransaction` rolls back changes made in the test method. It doesn't affect changes made by HTTP calls, which use their own transaction.
- HTTP tests need `io.rest-assured:rest-assured` with test scope. Not every generated project includes it.
- Use `@InjectMock` to replace a bean, and `@QuarkusIntegrationTest` to test the built JAR or native binary.

```java
// src/test/java/org/acme/FruitResourceTest.java
package org.acme;

import static io.restassured.RestAssured.given;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.notNullValue;
import static org.junit.jupiter.api.Assertions.assertEquals;

import io.quarkus.narayana.jta.QuarkusTransaction;
import io.quarkus.test.junit.QuarkusTest;
import io.restassured.http.ContentType;
import jakarta.inject.Inject;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

@QuarkusTest
class FruitResourceTest {

    @Inject
    Fruit.Repository fruits;

    @BeforeEach
    void clean() {
        QuarkusTransaction.requiringNew().run(fruits::deleteAll);
    }

    private static int post(String body) {
        return given().contentType(ContentType.JSON).body(body)
                .post("/fruits").statusCode();
    }

    @Test
    void createsAndLists() {
        given().contentType(ContentType.JSON).body("{\"name\":\"Pear\"}")
                .when().post("/fruits")
                .then().statusCode(201).body("id", notNullValue());

        given().get("/fruits").then().statusCode(200).body("name", contains("Pear"));
    }

    @Test
    void rejectsBadInput() {
        assertEquals(400, post("{\"name\":\" \"}"));
        assertEquals(201, post("{\"name\":\"Fig\"}"));
        assertEquals(409, post("{\"name\":\"Fig\"}"));
    }
}
```

## Native builds

- Start with the JVM build. Choose native for fast startup or low memory. It builds slowly, and long-running services are often faster on the JVM.
- Add `@RegisterForReflection` to classes that are only used through reflection, such as JSON types returned inside a plain `Response`.
- List extra files in `quarkus.native.resources.includes`, or they won't be in the binary.
- Run `@QuarkusIntegrationTest` tests against the native binary. JVM tests don't catch native problems.

## Check your work

```bash
./mvnw verify
./mvnw verify -Dnative   # only if you ship a native binary
```
